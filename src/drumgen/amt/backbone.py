"""The ``amt-tag`` backbone: the AMT backbone that reads the 12-id tag prefix (tag_tokens.py).

``amt-tag`` is a copy of the shared ``AMT`` backbone (drumgen.ar.backbone) with ``text_prompt=True``. The dataset and
sampler then build the structured JSON prompt themselves (``sample_prompt`` with its own dropout when training,
``format_prompt`` otherwise) and pass it to the tokenizer. Here the tokenizer is ``PrefixTokenizer``, which parses that
JSON into the 12 prefix ids.

The backbone is registered in ``BACKBONES`` at module top level. A spawned DataLoader worker imports this module when it
unpickles the dataset's ``PrefixTokenizer``, so the worker has the entry as well.

``install()`` makes ``drumgen.ar.train.run_training`` train AMT-Tag in the calling process: the tokenizer for the AMT
base is ``PrefixTokenizer``, and LoRA is wrapped by ``wrap_lora_amt_tag`` (the shared LoRA settings; trainable embedding
rows = the 88 kit rows + the 82 prefix rows, the prefix rows first written as the mean of all input rows + 0.01 sd
noise). The patches are attribute assignments in this process only.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

from drumgen.amt import tag_tokens as tt
from drumgen.ar.backbone import Backbone, register_backbone
from drumgen.ar.vocab import SEPARATOR, VOCAB_SIZE

log = logging.getLogger(__name__)

AMT_REVISION = "93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6"  # configs/data/amt_baseline_inputs.json

# AMT checkpoints were trained on SEPARATOR-delimited sequences without an eos
# token; padding with SEPARATOR keeps every input id inside the vocabulary.
AMT = Backbone(
    name="amt",
    default_model="stanford-crfm/music-medium-800k",
    offset=0,
    eos_id=None,
    pad_id=SEPARATOR,
    text_prompt=False,
    vocab_size=VOCAB_SIZE,
    embed_module="wte",
    untie_embeddings=True,
    default_revision=AMT_REVISION,
)
register_backbone(AMT)

NAME = "amt-tag"
AMT_TAG = dataclasses.replace(AMT, name=NAME, text_prompt=True)
register_backbone(AMT_TAG)  # top level on purpose: spawn workers import this module

AMT_REPO = "stanford-crfm/music-medium-800k"
MAX_POSITIONS = 1024  # AMT's learned positions
PREFIX_INIT_NOISE = 0.01
PREFIX_INIT_SEED = 0
MAP_FILE = "amt_tag_prefix.json"

_REPO_FUNCS: dict = {}


class PrefixTokenizer:
    """Stands where the text tokenizer stands: a format_prompt string -> the 12 prefix ids."""

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": tt.prompt_to_ids(text)}

    def save_pretrained(self, save_directory) -> None:
        """run_training saves the tokenizer next to the adapter: write the id map there."""
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / MAP_FILE).write_bytes((json.dumps(tt.describe(), indent=1) + "\n").encode("utf-8"))


def check_prefix_map(adapter_dir) -> None:
    """Refuse an adapter trained with another id map (a Trainer checkpoint dir has no map: warn)."""
    path = Path(adapter_dir) / MAP_FILE
    if not path.is_file():
        log.warning("%s has no %s; assuming the current prefix id map", adapter_dir, MAP_FILE)
        return
    if json.loads(path.read_bytes()) != json.loads(json.dumps(tt.describe())):
        raise ValueError(f"{path} differs from tag_tokens.describe(): the adapter used another prefix id map")


def resolve_model(name: str) -> str:
    """The AMT base pinned to AMT_REVISION, as its local snapshot directory; other names pass through.

    The offline cache here holds only that snapshot and no refs/main, so from_pretrained(name) cannot
    resolve the bare repo id."""
    if name != AMT_REPO:
        return name
    from huggingface_hub import snapshot_download

    return snapshot_download(AMT_REPO, revision=AMT_REVISION, local_files_only=True)


def prepare_config(cfg):
    """Check an AMT-Tag ``TrainConfig`` and pin the base model (in place); returns ``cfg``."""
    problems = []
    if cfg.backbone != NAME:
        problems.append(f"backbone must be {NAME!r}")
    if not cfg.kit_vocab:
        problems.append("kit_vocab must be true")
    if cfg.prompt_style != "structured":
        problems.append("prompt_style must be 'structured'")
    if cfg.mode != "anticipate":
        problems.append("mode must be 'anticipate'")
    if cfg.append_eos:
        problems.append("append_eos must be false (AMT has no eos)")
    if cfg.max_midi_tokens is None or tt.N_PREFIX + cfg.max_midi_tokens > min(cfg.max_length, MAX_POSITIONS):
        problems.append(f"need {tt.N_PREFIX} + max_midi_tokens <= max_length <= {MAX_POSITIONS}")
    if problems:
        raise ValueError("not an AMT-Tag config: " + "; ".join(problems))
    cfg.model_name = resolve_model(cfg.model_name)
    return cfg


def trainable_rows() -> list[int]:
    """The 88 kit rows, then the 82 prefix rows (42 song-info + 40 start/tag ids)."""
    from drumgen.data import drum_kit

    return drum_kit.kit_llm_token_ids(AMT_TAG.offset) + list(tt.PREFIX_IDS)


def init_prefix_rows(model, noise: float = PREFIX_INIT_NOISE, seed: int = PREFIX_INIT_SEED) -> None:
    """Write the 82 prefix rows of the input embedding: mean of all input rows + noise * per-dimension sd * N(0, 1).

    The noise comes from a CPU generator with a fixed seed, so it does not depend on the device or the global RNG.
    lm_head is left alone (it must already be untied)."""
    import torch

    emb = model.get_input_embeddings().weight
    if model.get_output_embeddings().weight is emb:
        raise RuntimeError("untie lm_head before writing the prefix rows")
    with torch.no_grad():
        w = emb.detach().float()
        mu, sd = w.mean(0).cpu(), w.std(0).cpu()
        z = torch.randn((len(tt.PREFIX_IDS), w.shape[1]), generator=torch.Generator().manual_seed(seed))
        emb[list(tt.PREFIX_IDS)] = (mu + noise * sd * z).to(device=emb.device, dtype=emb.dtype)


def wrap_lora_amt_tag(model, lora, kit_vocab: bool = False, backbone=AMT_TAG):
    """The shared ``wrap_lora`` (drumgen.ar.train) for ``amt-tag``, with the prefix rows added to the trainable rows.

    Same LoRA settings (targets + lm_head, r, alpha, dropout, no bias); ``trainable_token_indices`` gets the 88 kit rows
    + 82 prefix rows, and the prefix rows are written first (``init_prefix_rows``), because PEFT copies the current rows
    as the starting values. Other backbones go to the shared function.
    """
    if backbone.name != NAME:
        import drumgen.ar.train as T

        return _REPO_FUNCS.get("wrap_lora", T.wrap_lora)(model, lora, kit_vocab=kit_vocab, backbone=backbone)
    if not kit_vocab:
        raise ValueError("AMT-Tag trains the kit rows: kit_vocab must be true")
    from peft import LoraConfig, get_peft_model

    init_prefix_rows(model)
    targets = list(lora.target_modules)
    if "lm_head" not in targets:
        targets.append("lm_head")
    cfg = LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
        trainable_token_indices={backbone.embed_module: trainable_rows()},
    )
    peft_model = get_peft_model(model, cfg)
    peft_model.print_trainable_parameters()
    return peft_model


def _load_tokenizer(model_name=None, revision=None):
    """run_training calls load_tokenizer for text-prompt backbones; the AMT base gets
    PrefixTokenizer."""
    if model_name in (AMT_REPO, resolve_model(AMT_REPO)):
        return PrefixTokenizer()
    import drumgen.ar.train as T

    return _REPO_FUNCS.get("load_tokenizer", T.load_tokenizer)(model_name, revision)


def install() -> None:
    """Patch drumgen.ar.train in this process so that ``run_training`` trains AMT-Tag (idempotent)."""
    import drumgen.ar.train as T

    if T.wrap_lora is wrap_lora_amt_tag:
        return
    _REPO_FUNCS["wrap_lora"], _REPO_FUNCS["load_tokenizer"] = T.wrap_lora, T.load_tokenizer
    T.wrap_lora, T.load_tokenizer = wrap_lora_amt_tag, _load_tokenizer


def load_amt_tag_adapter(adapter_dir, cfg, device: str | None = None):
    """Base model set up as at the start of AMT-Tag training (untied, kit rows, prefix rows), then the adapter.

    The adapter restores every trainable row (88 kit + 82 prefix) to its trained value and the LoRA weights. As in the
    shared ``load_adapter``, the lm_head kit rows get fresh init noise (they are not in the adapter).
    """
    from peft import PeftModel

    from drumgen.ar.train import init_kit_embeddings, load_base_model

    check_prefix_map(adapter_dir)
    prepare_config(cfg)
    base = load_base_model(cfg, device)
    init_kit_embeddings(base, cfg.kit_init_noise, AMT_TAG.offset)
    init_prefix_rows(base)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    return model
