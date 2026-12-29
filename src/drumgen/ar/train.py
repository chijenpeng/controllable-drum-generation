"""LoRA supervised fine-tuning of MIDI-LLM on drum/control segments.

The base model is loaded from the Hub, wrapped with a PEFT LoRA adapter and
trained with the Hugging Face ``Trainer`` on the sequences produced by
:mod:`drumgen.data`.  Only the adapter weights are saved.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from drumgen.ar.backbone import ALL_LINEAR, Backbone, get_backbone
from drumgen.ar.vocab import LLAMA_VOCAB_SIZE
from drumgen.data import drum_kit
from drumgen.data.dataset import AugmentConfig, LazySegments, PadCollator, SegmentDataset
from drumgen.midillm.backbone import MIDI_LLM

log = logging.getLogger(__name__)

DEFAULT_MODEL = MIDI_LLM.default_model


@dataclass
class LoraSettings:
    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(ALL_LINEAR))


@dataclass
class TrainConfig:
    # data
    data_dir: str = "data/processed/slakh_w20"
    extra_data_dirs: list[str] = field(default_factory=list)  # mixed in (multi-task); "path:k" repeats k times
    eval_data_dirs: list[str] = field(default_factory=list)  # evaluation only: <dir>/<eval_split>.jsonl must exist
    train_split: str = "train"
    eval_split: str = "validation"
    limit_train: int | None = None
    limit_eval: int | None = None  # evaluate on this many segments, evenly spaced over the eval files
    # how limit_eval picks its segments: "spread" (evenly spaced; the MIDI-LLM runs on the re-cut data) or "head"
    # (the first N, as the AMT-Tag and AMT-CLaMP runs)
    limit_eval_mode: str = "spread"
    train_song_fraction: float | None = None
    train_song_fraction_seed: int = 0
    train_song_manifest: str | None = None
    mode: str = "anticipate"  # or "concat"
    max_length: int = 2048
    instr_drop_prob: float = 0.5
    attr_drop_prob: float = 0.3
    task_only_prob: float = 0.15
    prompt_style: str = "structured"  # structured | task_only (MIDI-only baseline) | caption | caption+tags | mixed
    prompt_mix: dict[str, float] | None = None  # prompt_style mixed: weights of tags / caption / both
    caption_drop_prob: float = 0.3  # attribute dropout of load-time captions
    append_eos: bool = True
    max_midi_tokens: int | None = None  # cap on the AMT part (flag + events), independent of the prompt
    # model
    backbone: str = "midi-llm"  # midi-llm | amt (see drumgen.ar.backbone)
    model_name: str = DEFAULT_MODEL
    model_revision: str | None = None  # Hub revision; None = the backbone's pin if model_name is its default model
    dtype: str = "bfloat16"  # weights dtype: bfloat16 | float16 | float32
    lora: LoraSettings = field(default_factory=LoraSettings)
    kit_vocab: bool = False  # data built with --drum-map kit: init + train the 88 kit ids, LoRA on lm_head
    kit_init_noise: float = 0.01
    gradient_checkpointing: bool = True
    attn_implementation: str | None = None  # e.g. "flash_attention_2" or "sdpa"
    # optimisation
    output_dir: str = "outputs/phase0"
    learning_rate: float = 2e-4
    num_train_epochs: float = 3.0
    max_steps: int = -1
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 3
    # stop after this many evaluations (every eval_steps) without a new best eval_loss; None = train to the end
    early_stopping_patience: int | None = None
    seed: int = 0
    dataloader_num_workers: int = 2
    report_to: list[str] = field(default_factory=lambda: ["none"])
    run_name: str | None = None
    resume_from_checkpoint: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw = _deep_update(raw, overrides or {})
        lora = LoraSettings(**raw.pop("lora", {}))
        return cls(lora=lora, **raw)

    def to_dict(self) -> dict:
        return asdict(self)


def _deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """``["lora.r=8", "max_steps=3"]`` -> nested dict with YAML-parsed values."""
    out: dict[str, Any] = {}
    for p in pairs:
        key, _, val = p.partition("=")
        node = out
        parts = key.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def pick_device() -> str:
    if torch.cuda.is_available():
        local_rank = os.environ.get("LOCAL_RANK")
        if local_rank is not None:
            torch.cuda.set_device(int(local_rank))
            return f"cuda:{local_rank}"
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def base_revision(model_name: str, backbone: str, revision: str | None = None) -> str | None:
    """Hub revision to load: ``revision`` if given, else the backbone's pin when ``model_name`` is its default model."""
    if revision is not None:
        return revision
    spec = get_backbone(backbone)
    return spec.default_revision if model_name == spec.default_model else None


def load_tokenizer(model_name: str = DEFAULT_MODEL, revision: str | None = None):
    revision = base_revision(model_name, MIDI_LLM.name, revision)  # the only backbone with a Hub text tokenizer
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision, pad_token="<|eot_id|>")
    return tok


def load_base_model(cfg: TrainConfig, device: str | None = None):
    device = device or pick_device()
    dtype = getattr(torch, cfg.dtype)
    revision = base_revision(cfg.model_name, cfg.backbone, cfg.model_revision)
    kwargs: dict[str, Any] = {"dtype": dtype, "revision": revision}
    attn = required_attn_implementation(cfg.model_name, cfg.attn_implementation, revision)
    if attn:
        kwargs["attn_implementation"] = attn
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
    backbone = get_backbone(cfg.backbone)
    vocab = model.get_input_embeddings().weight.shape[0]
    if vocab != backbone.vocab_size:
        log.warning("unexpected vocab size %d (expected %d for %s)", vocab, backbone.vocab_size, cfg.backbone)
    if backbone.untie_embeddings:
        untie_output_embeddings(model)
    return model.to(device)


def required_attn_implementation(model_name: str, requested: str | None, revision: str | None = None) -> str | None:
    """Attention backend that computes the checkpoint's attention exactly.

    GPT-2 checkpoints trained with ``scale_attn_by_inverse_layer_idx`` (the
    Stanford CRFM AMT models) are only computed correctly by the eager path:
    transformers' SDPA path ignores the per-layer scaling, which raises the AMT
    drum-token loss from about 1.1 to about 6.  Such checkpoints always load eager.
    """
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    if getattr(config, "scale_attn_by_inverse_layer_idx", False) and requested != "eager":
        log.warning(
            "%s scales attention by inverse layer index; using eager attention instead of %s",
            model_name,
            requested or "the default",
        )
        return "eager"
    return requested


@torch.no_grad()
def untie_output_embeddings(model) -> None:
    """Give a weight-tied model its own output layer, initialised from the input embedding."""
    model.config.tie_word_embeddings = False
    model.get_output_embeddings().weight = torch.nn.Parameter(model.get_input_embeddings().weight.detach().clone())


@torch.no_grad()
def init_kit_embeddings(model, noise: float = 0.01, offset: int = LLAMA_VOCAB_SIZE) -> None:
    """Seed the 88 kit ids from the pretrained GM drum rows (input embedding and lm_head).

    Sources are snapshotted first because kit ids overlap the GM pitch range.
    """
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    pairs = drum_kit.kit_init_pairs(offset)
    src_e = {src: emb[src].clone() for _, src in pairs}
    src_h = {src: head[src].clone() for _, src in pairs}
    for new, src in pairs:
        emb[new] = src_e[src] + noise * src_e[src].std() * torch.randn_like(src_e[src])
        head[new] = src_h[src] + noise * src_h[src].std() * torch.randn_like(src_h[src])
    log.info("initialised %d kit ids from GM drum embeddings", len(pairs))


def wrap_lora(model, lora: LoraSettings, kit_vocab: bool = False, backbone: Backbone = MIDI_LLM):
    targets = list(lora.target_modules)
    extra: dict[str, Any] = {}
    if kit_vocab:
        if "lm_head" not in targets:
            targets.append("lm_head")  # low-rank adaptation of the output layer for the new ids
        extra["trainable_token_indices"] = {backbone.embed_module: drum_kit.kit_llm_token_ids(backbone.offset)}
    cfg = LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
        **extra,
    )
    peft_model = get_peft_model(model, cfg)
    peft_model.print_trainable_parameters()
    return peft_model


def load_adapter(adapter_dir: str | Path, cfg: TrainConfig | None = None, device: str | None = None):
    """Load base model + trained LoRA adapter for inference."""
    cfg = cfg or TrainConfig()
    base = load_base_model(cfg, device)
    if cfg.kit_vocab:  # trained rows are restored by the adapter
        init_kit_embeddings(base, cfg.kit_init_noise, get_backbone(cfg.backbone).offset)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    return model


def data_files(cfg: TrainConfig) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """(train, eval) JSONL files with repeat counts.

    ``extra_data_dirs`` are mixed into training (and contribute their eval split
    if present); ``eval_data_dirs`` are evaluation-only, e.g. a held-out
    validation build that has no train split.
    """
    data_dir = Path(cfg.data_dir)
    train_files: list[tuple[Path, int]] = [(data_dir / f"{cfg.train_split}.jsonl", 1)]
    eval_files: list[tuple[Path, int]] = []
    if (data_dir / f"{cfg.eval_split}.jsonl").is_file():
        eval_files.append((data_dir / f"{cfg.eval_split}.jsonl", 1))
    for spec in cfg.extra_data_dirs:
        path, _, rep = spec.partition(":")
        train_files.append((Path(path) / f"{cfg.train_split}.jsonl", int(rep) if rep else 1))
        extra_eval = Path(path) / f"{cfg.eval_split}.jsonl"
        if extra_eval.is_file():
            eval_files.append((extra_eval, 1))
        log.info("mixing in %s x%s", path, rep or "1")
    for path in cfg.eval_data_dirs:
        eval_file = Path(path) / f"{cfg.eval_split}.jsonl"
        if not eval_file.is_file():
            raise FileNotFoundError(f"eval_data_dirs entry has no {cfg.eval_split} split: {eval_file}")
        eval_files.append((eval_file, 1))
    return train_files, eval_files


def build_datasets(cfg: TrainConfig, tokenizer):
    aug = AugmentConfig(
        instr_drop_prob=cfg.instr_drop_prob,
        attr_drop_prob=cfg.attr_drop_prob,
        task_only_prob=cfg.task_only_prob,
        prompt_style=cfg.prompt_style,
        prompt_mix=cfg.prompt_mix,
        caption_drop_prob=cfg.caption_drop_prob,
        mode=cfg.mode,  # type: ignore[arg-type]
        max_length=cfg.max_length,
        backbone=cfg.backbone,
        append_eos=cfg.append_eos,
        max_midi_tokens=cfg.max_midi_tokens,
    )
    train_files, eval_files = data_files(cfg)
    # lazy views: only byte offsets are held in memory (scales to large GigaMIDI subsets)
    train_segs = LazySegments(train_files)
    eval_segs = LazySegments(eval_files)
    if cfg.train_song_fraction is not None:
        if cfg.extra_data_dirs:
            raise ValueError("train_song_fraction currently requires a single data_dir")
        manifest = cfg.train_song_manifest or str(
            Path(cfg.output_dir) / f"song_fraction_{cfg.train_song_fraction:g}_seed{cfg.train_song_fraction_seed}.json"
        )
        train_segs = train_segs.select_song_fraction(
            cfg.train_song_fraction,
            seed=cfg.train_song_fraction_seed,
            manifest_path=manifest,
        )
        log.info("selected song fraction %.3f using %s", cfg.train_song_fraction, manifest)
    if cfg.extra_data_dirs:
        train_segs = train_segs.shuffled(cfg.seed)
    if cfg.limit_train:
        train_segs = train_segs.head(cfg.limit_train)
    if cfg.limit_eval:  # evenly spaced over the file: its segments are ordered by song, head() would cover few songs
        if cfg.limit_eval_mode == "head":
            eval_segs = eval_segs.head(cfg.limit_eval)
        elif cfg.limit_eval_mode == "spread":
            eval_segs = eval_segs.spread(cfg.limit_eval)
        else:
            raise ValueError(f"limit_eval_mode must be 'spread' or 'head', got {cfg.limit_eval_mode!r}")
    log.info("train segments: %d | eval segments: %d", len(train_segs), len(eval_segs))
    train_ds = SegmentDataset(train_segs, tokenizer, aug, seed=cfg.seed, train=True)
    eval_ds = SegmentDataset(eval_segs, tokenizer, aug, seed=cfg.seed, train=False) if len(eval_segs) else None
    return train_ds, eval_ds


def make_callbacks(cfg: TrainConfig, has_eval: bool) -> list:
    """Trainer callbacks: early stopping on eval_loss when ``early_stopping_patience`` is set."""
    if cfg.early_stopping_patience is None:
        return []
    if not has_eval:
        raise ValueError("early_stopping_patience needs an evaluation set (eval_data_dirs / validation split)")
    if cfg.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be >= 1")
    return [EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)]


def run_training(cfg: TrainConfig) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    device = pick_device()
    log.info("device: %s", device)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        (out / "train_config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    backbone = get_backbone(cfg.backbone)
    tokenizer = load_tokenizer(cfg.model_name, cfg.model_revision) if backbone.text_prompt else None
    model = load_base_model(cfg, device)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if cfg.kit_vocab:
        init_kit_embeddings(model, cfg.kit_init_noise, backbone.offset)
    model = wrap_lora(model, cfg.lora, kit_vocab=cfg.kit_vocab, backbone=backbone)

    train_ds, eval_ds = build_datasets(cfg, tokenizer)

    args = TrainingArguments(
        output_dir=str(out),
        run_name=cfg.run_name or out.name,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler_type,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=eval_ds is not None,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=(device.startswith("cuda") and cfg.dtype == "bfloat16"),
        fp16=(device.startswith("cuda") and cfg.dtype == "float16"),
        gradient_checkpointing=False,  # enabled manually above (PEFT-friendly kwargs)
        ddp_find_unused_parameters=False if int(os.environ.get("WORLD_SIZE", "1")) > 1 else None,
        dataloader_num_workers=cfg.dataloader_num_workers,
        remove_unused_columns=False,
        report_to=cfg.report_to,
        seed=cfg.seed,
        save_safetensors=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PadCollator(pad_id=backbone.pad_id),
        callbacks=make_callbacks(cfg, eval_ds is not None),
    )
    result = trainer.train(resume_from_checkpoint=cfg.resume_from_checkpoint)
    trainer.save_model(str(out / "adapter"))  # adapter weights only
    if tokenizer is not None and trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(out / "adapter"))

    summary = {"train": result.metrics}
    if eval_ds is not None:
        ev = trainer.evaluate()
        ev["eval_perplexity"] = math.exp(ev["eval_loss"]) if "eval_loss" in ev else None
        summary["eval"] = ev
    if trainer.is_world_process_zero():
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("done: %s", json.dumps(summary, indent=2))
    return summary
