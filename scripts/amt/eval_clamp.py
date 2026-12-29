"""Run the AMT-Tag evaluation entry points, unchanged, on an AMT-CLaMP adapter.

The only difference from running them directly: ``backbone.load_amt_tag_adapter`` is replaced in this process by
``drumgen.amt.clamp.load_amt_clamp`` (the same LoRA loading plus the trained CLaMP 3 projection). Windows, requests,
seeds, sampling, stop rule and scoring are identical.

The first argument picks the entry point: tag_control, quality (quality, tag gain, delta-NLL) or generate.

    python scripts/amt/eval_clamp.py tag_control generate --adapter checkpoints/amt_clamp --out <out>
    python scripts/amt/eval_clamp.py quality --adapter checkpoints/amt_clamp --out <out> --skip-nll

Environment: DRUMGEN_ROOT, DRUMGEN_DATA (drumgen.paths), CLAMP3 (clamp3/code), VEC_CACHE (sentence_vectors.npz,
optional). Scoring needs no model, so ``scripts/eval/tag_control.py score`` / ``analyze`` are run directly.
"""

from __future__ import annotations

import os
import sys

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import clamp as tc
from drumgen.amt import eval_quality, generate, tag_control

#: The evaluation entry points that can run on an AMT-CLaMP adapter.
TARGETS = {"tag_control": tag_control.main, "quality": eval_quality.main, "generate": generate.main}

_load = amt_backbone.load_amt_tag_adapter


def load(adapter_dir, cfg, device=None):
    vectors = tc.SentenceVectors(os.environ["CLAMP3"], cache_path=os.environ.get("VEC_CACHE"))
    lookup, seen = vectors.__call__, []

    class Logged:
        def __call__(self, sentence):
            if len(seen) < 3:
                seen.append(sentence)
                print(f"AMT-CLaMP sentence: {sentence!r} (cached: {sentence in vectors.cache})", flush=True)
            return lookup(sentence)

    amt_backbone.load_amt_tag_adapter = _load  # load_amt_clamp calls the original loader itself
    try:
        model = tc.load_amt_clamp(adapter_dir, cfg, Logged(), device)
    finally:
        amt_backbone.load_amt_tag_adapter = load
    norm = float(model.text_proj.proj.weight.norm())
    if norm == 0:
        raise SystemExit("text_proj is all zeros: the trained projection was not loaded")
    print(f"AMT-CLaMP loaded from {adapter_dir}; text_proj norm {norm:.3f}", flush=True)
    return model


amt_backbone.load_amt_tag_adapter = load

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TARGETS:
        raise SystemExit("usage: eval_clamp.py {tag_control|quality|generate} <that script's arguments>")
    TARGETS[sys.argv[1]](sys.argv[2:])
