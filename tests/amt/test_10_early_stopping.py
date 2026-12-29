"""Test 10: early stopping in scripts/amt/train.py (CPU, the tiny data of test 4).

b and c train a tiny randomly initialised GPT-2 with AMT's vocabulary, put where the pinned AMT base is looked up (a
temporary Hugging Face cache), so they need no model weights: what they check is the training loop.

a  configs/amt/amt_tag_earlier.yaml = configs/amt/amt_tag.yaml except num_train_epochs, max_steps, eval_steps,
   save_steps, early_stopping_patience, output_dir and per_device_eval_batch_size (1, as the release);
   TrainConfig reads the key (None for amt_tag.yaml).
b  scripts/amt/train.py with learning rate 0, so the eval loss never goes down, eval and save every step, max_steps 4:
   with early_stopping_patience 2 it stops at step 3 (best = step 1, then 2 evaluations without a lower loss) and
   still writes adapter/, summary.json and the key in train_config.yaml; without the key it runs all 4 steps.
   Both runs start from the same weights (same eval loss): main() seeds torch before the kit-row noise is drawn.
c  Resume: patience 3, stopped by max_steps at step 2 (counter 1); resumed from checkpoint-2 with max_steps 10, it
   stops at step 4, so the counter came back from the checkpoint (a fresh counter would stop at step 5), and the eval
   loss after the resume equals the one before (the resumed run rebuilt the same model, kit rows included).
"""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import atexit
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import torch
import yaml
from transformers import GPT2Config, GPT2LMHeadModel

from drumgen.amt import backbone as amt_backbone
from drumgen.ar.train import TrainConfig
from drumgen.ar.vocab import VOCAB_SIZE
from drumgen.paths import CONFIGS, REPO_ROOT

CONV_YAML = CONFIGS / "amt" / "amt_tag_earlier.yaml"


def tiny_amt_cache(root: Path) -> Path:
    """A Hugging Face cache holding a tiny random model as the pinned AMT base snapshot; returns the hub folder."""
    hub = root / "hub"
    repo = hub / ("models--" + amt_backbone.AMT_REPO.replace("/", "--"))
    torch.manual_seed(0)
    GPT2LMHeadModel(
        GPT2Config(
            vocab_size=VOCAB_SIZE,
            n_positions=1024,
            n_embd=4,
            n_layer=1,
            n_head=1,
            bos_token_id=0,
            eos_token_id=0,
            scale_attn_by_inverse_layer_idx=True,
        )
    ).save_pretrained(repo / "snapshots" / amt_backbone.AMT_REVISION)
    return hub


def run_train(out: Path, *sets: str) -> subprocess.CompletedProcess:
    """scripts/amt/train.py on the tiny data with learning rate 0, eval + save every step, no DataLoader workers."""
    d = C.tiny_data_dir().as_posix()
    return subprocess.run(
        [
            *C.PYTHON_ON_CPU,
            str(REPO_ROOT / "scripts" / "amt" / "train.py"),
            "--config",
            str(C.AMT_TAG_YAML),
            "--set",
            f"data_dir={d}",
            f"eval_data_dirs=[{d}]",
            f"output_dir={out.as_posix()}",
            "dtype=float32",
            "learning_rate=0",
            "eval_steps=1",
            "save_steps=1",
            "logging_steps=1",
            "limit_eval=2",
            "gradient_accumulation_steps=1",
            "dataloader_num_workers=0",
            *sets,
        ],
        cwd=REPO_ROOT,
        env=dict(os.environ, HF_HUB_CACHE=str(out.parent / "hub")),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )


def last_state(out: Path) -> dict:
    """trainer_state.json of the newest checkpoint (the step where training ended)."""
    newest = max(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return json.loads((newest / "trainer_state.json").read_bytes())


def counter(state: dict) -> int:
    return state["stateful_callbacks"]["EarlyStoppingCallback"]["attributes"]["early_stopping_patience_counter"]


class EarlyStopping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="amt_tag_es_"))
        atexit.register(shutil.rmtree, cls.tmp, True)
        tiny_amt_cache(cls.tmp)

    def test_a_config(self):
        base = yaml.safe_load(C.AMT_TAG_YAML.read_text(encoding="ascii"))
        conv = yaml.safe_load(CONV_YAML.read_text(encoding="ascii"))  # ascii: configs are read with the locale encoding
        diff = {k for k in set(base) | set(conv) if base.get(k) != conv.get(k)}
        self.assertEqual(
            diff,
            {
                "num_train_epochs",
                "max_steps",
                "eval_steps",
                "save_steps",
                "early_stopping_patience",
                "output_dir",
                "per_device_eval_batch_size",
            },
        )
        self.assertEqual(
            [
                conv[k]
                for k in (
                    "num_train_epochs",
                    "max_steps",
                    "eval_steps",
                    "save_steps",
                    "early_stopping_patience",
                    "per_device_eval_batch_size",
                )
            ],
            [3, -1, 500, 500, 6, 1],
        )
        self.assertEqual(conv["output_dir"], "runs/amt_tag_earlier")
        self.assertEqual(TrainConfig.from_yaml(CONV_YAML).early_stopping_patience, 6)
        self.assertIsNone(TrainConfig.from_yaml(C.AMT_TAG_YAML).early_stopping_patience)
        C.note(
            f"test 10a: amt_tag_earlier.yaml = amt_tag.yaml except {sorted(diff)}; "
            f"learning rate {conv['learning_rate']}"
        )

    def test_b_stops_after_patience(self):
        t0 = time.time()
        out = self.tmp / "stop"
        p = run_train(out, "max_steps=4", "early_stopping_patience=2")
        self.assertEqual(p.returncode, 0, p.stderr[-4000:])
        st = last_state(out)
        evals = [h["eval_loss"] for h in st["log_history"] if "eval_loss" in h]
        self.assertEqual(len(set(evals)), 1, evals)  # learning rate 0: the eval loss never goes down
        self.assertEqual((st["global_step"], st["best_global_step"], counter(st)), (3, 1, 2))
        self.assertEqual(
            st["stateful_callbacks"]["EarlyStoppingCallback"]["args"],
            {"early_stopping_patience": 2, "early_stopping_threshold": 0.0},
        )
        self.assertFalse((out / "checkpoint-4").exists())
        self.assertTrue((out / "adapter" / "adapter_model.safetensors").is_file())
        self.assertIn("eval_loss", json.loads((out / "summary.json").read_bytes())["eval"])
        saved = yaml.safe_load((out / "train_config.yaml").read_text(encoding="utf-8"))
        self.assertEqual(saved["early_stopping_patience"], 2)
        t_stop = time.time() - t0

        plain = self.tmp / "plain"
        p = run_train(plain, "max_steps=4")
        self.assertEqual(p.returncode, 0, p.stderr[-4000:])
        st_plain = last_state(plain)
        self.assertEqual(st_plain["global_step"], 4)
        self.assertEqual({h["eval_loss"] for h in st_plain["log_history"] if "eval_loss" in h}, set(evals))
        self.assertNotIn("EarlyStoppingCallback", st_plain["stateful_callbacks"])
        self.assertIsNone(
            yaml.safe_load((plain / "train_config.yaml").read_text(encoding="utf-8"))["early_stopping_patience"]
        )
        C.note(
            f"test 10b: eval loss {evals[0]:.4f} at every step; patience 2 stopped at step 3 of 4 (best 1, "
            f"counter 2) in {t_stop:.0f} s; without the key: all 4 steps, no callback, same eval loss"
        )

    def test_c_resume_keeps_the_counter(self):
        out = self.tmp / "resume"
        p = run_train(out, "max_steps=2", "early_stopping_patience=3")
        self.assertEqual(p.returncode, 0, p.stderr[-4000:])
        st = last_state(out)
        self.assertEqual((st["global_step"], counter(st)), (2, 1))
        p = run_train(
            out,
            "max_steps=10",
            "early_stopping_patience=3",
            f"resume_from_checkpoint={(out / 'checkpoint-2').as_posix()}",
        )
        self.assertEqual(p.returncode, 0, p.stderr[-4000:])
        st = last_state(out)
        self.assertEqual((st["global_step"], st["best_global_step"], counter(st)), (4, 1, 3))
        evals = [h["eval_loss"] for h in st["log_history"] if "eval_loss" in h]
        self.assertEqual((len(evals), len(set(evals))), (4, 1), evals)  # steps 1-2 before the resume, 3-4 after
        C.note(
            f"test 10c: patience 3: max_steps 2 left counter 1; resumed from checkpoint-2, stopped at step 4 "
            f"(counter restored; a fresh counter would stop at 5); eval loss {evals[0]:.4f} before and after"
        )


if __name__ == "__main__":
    unittest.main()
