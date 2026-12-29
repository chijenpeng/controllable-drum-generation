"""Train AMT-CLaMP (see drumgen/amt/clamp.py) to convergence, the same way the converged AMT-Tag was trained.

The body follows ``drumgen.ar.train.run_training`` with three additions: the AMT-Tag setup
(``prepare_config`` + ``install``), the text projection + embedding hook, and early stopping on eval_loss
(patience from the config's ``early_stopping_patience``, as in the AMT-Tag run to convergence).

    python scripts/amt/train_clamp.py --config configs/amt/amt_clamp.yaml \
        --clamp3 <clamp3 clone>/code --set data_dir=$V "eval_data_dirs=[$V]" output_dir=runs/amt_clamp

``--smoke`` trains 2 steps on 8 windows (checks the pipeline end to end, any device).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import yaml

import drumgen.ar.train as T  # noqa: E402
from drumgen.amt import backbone as amt_backbone
from drumgen.amt import clamp as tc
from drumgen.ar.train import (
    TrainConfig,
    build_datasets,
    init_kit_embeddings,
    load_base_model,  # noqa: E402
    parse_overrides,
    pick_device,
)
from drumgen.data.dataset import PadCollator  # noqa: E402

log = logging.getLogger("amt_clamp")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--clamp3", required=True, help="CLaMP 3 clone's code/ dir, with the C2 weights inside")
    ap.add_argument(
        "--vec-cache", default=None, help=".npz sentence cache (default: <output_dir>/sentence_vectors.npz)"
    )
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    raw = yaml.safe_load(Path(args.config).read_text())
    overrides = parse_overrides(args.set)
    patience = int(overrides.pop("early_stopping_patience", raw.pop("early_stopping_patience", 0)) or 0)
    if args.smoke:
        overrides.update(
            {
                "max_steps": 2,
                "limit_train": 8,
                "limit_eval": 4,
                "eval_steps": 2,
                "save_steps": 2,
                "gradient_accumulation_steps": 1,
                "per_device_train_batch_size": 1,
                "dataloader_num_workers": 0,
            }
        )
    tmp = Path(args.config).with_suffix(".resolved.yaml")
    tmp.write_text(yaml.safe_dump(raw, sort_keys=False))
    cfg = amt_backbone.prepare_config(TrainConfig.from_yaml(tmp, overrides))
    tmp.unlink()
    amt_backbone.install()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    device = pick_device()
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    conf = cfg.to_dict() | {"early_stopping_patience": patience, "text_cond": tc.describe(), "clamp3": args.clamp3}
    (out / "train_config.yaml").write_text(yaml.safe_dump(conf, sort_keys=False))

    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    from drumgen.ar.backbone import get_backbone

    backbone = get_backbone(cfg.backbone)
    tokenizer = T.load_tokenizer(cfg.model_name, cfg.model_revision)
    model = load_base_model(cfg, device)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    init_kit_embeddings(model, cfg.kit_init_noise, backbone.offset)
    model = T.wrap_lora(model, cfg.lora, kit_vocab=cfg.kit_vocab, backbone=backbone)

    vectors = tc.SentenceVectors(
        args.clamp3,
        cache_path=args.vec_cache or out / "sentence_vectors.npz",
        device="cuda" if device == "cuda" else "cpu",
    )
    train_ds, eval_ds = build_datasets(cfg, tokenizer)
    n = vectors.warm(s.tags for ds in (train_ds, eval_ds) if ds is not None for s in ds.segments)
    vectors.save()
    log.info("sentence cache: %d sentences (%d possible from the data)", len(vectors.cache), n)
    tp = tc.attach(model, vectors)
    log.info("text_proj params: %d", sum(p.numel() for p in tp.parameters()))

    targs = TrainingArguments(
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
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=(device == "cuda" and cfg.dtype == "bfloat16"),
        fp16=(device == "cuda" and cfg.dtype == "float16"),
        gradient_checkpointing=False,
        dataloader_num_workers=cfg.dataloader_num_workers,
        remove_unused_columns=False,
        report_to=cfg.report_to,
        seed=cfg.seed,
        save_safetensors=True,
        prediction_loss_only=True,
    )
    callbacks = [tc.make_callback(tp)]
    if patience:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PadCollator(pad_id=backbone.pad_id),
        callbacks=callbacks,
    )
    resume = cfg.resume_from_checkpoint
    if resume in (True, "true", "True", "latest"):
        from transformers.trainer_utils import get_last_checkpoint

        resume = get_last_checkpoint(str(out))
    if resume:  # the adapter and optimizer come back through the Trainer; the projection does not
        tc.load_proj(tp, resume)
        log.info("resuming from %s (text_proj loaded)", resume)
    result = trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    tc.save_proj(tp, out / "adapter")
    vectors.save()

    ev = trainer.evaluate()
    ev["eval_perplexity"] = math.exp(ev["eval_loss"])
    summary = {
        "train": result.metrics,
        "eval": ev,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "global_step": trainer.state.global_step,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "trainer_state_full.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    log.info("done: %s", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
