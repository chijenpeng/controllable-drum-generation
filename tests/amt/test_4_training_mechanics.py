"""Test 4: training mechanics on CPU with the real AMT base (fp32, a tiny batch, one step).

a  The model set up as run_training does (load, untie, kit rows, then LoRA through the installed wrap_lora_amt_tag):
   one step on two windows. The loss is finite; gradients reach only LoRA and the 88 + 40 + 42 rows; saving the
   adapter and loading it back (backbone.load_amt_tag_adapter) restores the trained rows exactly.
b  The scripts as they will be run: scripts/amt/train.py (run_training with configs/amt/amt_tag.yaml) for one step with
   one spawn DataLoader worker, then scripts/amt/generate.py on the adapter it saved.
c  A DataLoader with 2 spawn workers yields the same batches as the main process.
"""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import atexit
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch
from peft import get_peft_model_state_dict
from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
from safetensors import safe_open
from torch.utils.data import DataLoader

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import tag_tokens as tt
import drumgen.ar.train as T
from drumgen.data import drum_kit
from drumgen.data.dataset import PadCollator
from drumgen.paths import REPO_ROOT

KIT = drum_kit.kit_llm_token_ids(0)
ROWS = amt_backbone.trainable_rows()


def token_layer(model) -> TrainableTokensLayer:
    layers = [m for m in model.modules() if isinstance(m, TrainableTokensLayer)]
    if len(layers) != 1:
        raise AssertionError(f"expected one trainable-token layer, found {len(layers)}")
    return layers[0]


def rows_in_use(batch) -> set:
    """Input ids whose embedding reaches the loss: positions before the last labelled one (logits at p score
    label p + 1, and attention is causal)."""
    used = set()
    for ids, lab in zip(batch["input_ids"], batch["labels"]):
        last = int((lab != -100).nonzero().max())
        used |= set(ids[:last].tolist())
    return used


class TrainingMechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = C.tiny_data_dir()
        cls.tmp = Path(tempfile.mkdtemp(prefix="amt_tag_train_"))
        atexit.register(shutil.rmtree, cls.tmp, True)
        d = cls.data.as_posix()
        cls.overrides = {"data_dir": d, "eval_data_dirs": [d], "dtype": "float32"}

    def test_a_one_step_gradients_and_adapter_round_trip(self):
        C.need_amt_weights()
        cfg = C.amt_tag_config(**self.overrides)
        # install() patches drumgen.ar.train for the whole process: put the originals back after this test
        self.addCleanup(setattr, T, "wrap_lora", T.wrap_lora)
        self.addCleanup(setattr, T, "load_tokenizer", T.load_tokenizer)
        amt_backbone.install()
        model = T.load_base_model(cfg, "cpu")  # as run_training, on CPU in fp32
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        T.init_kit_embeddings(model, cfg.kit_init_noise, amt_backbone.AMT_TAG.offset)
        pre = model.get_input_embeddings().weight.detach().clone()
        head = model.get_output_embeddings().weight.detach().clone()
        model = T.wrap_lora(model, cfg.lora, kit_vocab=cfg.kit_vocab, backbone=T.get_backbone(cfg.backbone))

        layer = token_layer(model)
        self.assertEqual(layer.token_indices["default"], ROWS)
        self.assertEqual(len(ROWS), 88 + 40 + 42)
        delta = layer.trainable_tokens_delta["default"]
        self.assertEqual(tuple(delta.shape), (170, pre.shape[1]))
        # prefix rows: written as mean + 0.01 sd noise (input side only); kit rows as the shared init left them
        mu, sd = pre.mean(0), pre.std(0)
        prefix_rows = delta.detach()[88:]
        self.assertTrue(torch.all((prefix_rows - mu).abs() <= 0.06 * sd + 1e-7))
        self.assertEqual(len({tuple(r.tolist()) for r in prefix_rows}), 82)
        self.assertTrue(torch.equal(delta.detach()[:88], pre[KIT]))
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertTrue(all(".lora_A." in n or ".lora_B." in n or "trainable_tokens_delta" in n for n in trainable))
        self.assertEqual(
            {n.split(".lora_")[0].rsplit(".", 1)[-1] for n in trainable if ".lora_" in n},
            {"c_attn", "c_proj", "c_fc", "lm_head"},
        )
        lm_head = model.base_model.model.lm_head
        self.assertTrue(torch.equal(lm_head.base_layer.weight, head))  # lm_head untouched by the prefix init

        train_ds, eval_ds = T.build_datasets(cfg, amt_backbone.PrefixTokenizer())
        collate = PadCollator(pad_id=amt_backbone.AMT_TAG.pad_id)
        batch = collate([train_ds[0], train_ds[1]])
        self.assertTrue(torch.all(batch["input_ids"][:, 0] == tt.START_ID))
        model.train()
        out = model(**batch)
        self.assertTrue(torch.isfinite(out.loss))
        out.loss.backward()
        with_grad = {n for n, p in model.named_parameters() if p.grad is not None}
        self.assertLessEqual(with_grad, trainable)  # nothing frozen has a gradient
        for n, p in model.named_parameters():
            if ".lora_B." in n:  # B starts at zero, so A's gradients are zero at the first step; B's are not
                self.assertGreater(float(p.grad.abs().sum()), 0.0, n)
        used = rows_in_use(batch)
        row_has_grad = (delta.grad.abs().sum(1) > 0).tolist()
        self.assertEqual(row_has_grad, [r in used for r in ROWS])  # exactly the rows the batch reads
        base_emb = layer.base_layer.weight.detach().clone()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
        before = delta.detach().clone()
        opt.step()
        moved = ((delta.detach() - before).abs().sum(1) > 0).tolist()
        self.assertEqual(moved, row_has_grad)
        self.assertTrue(torch.equal(layer.base_layer.weight, base_emb))
        self.assertTrue(torch.equal(lm_head.base_layer.weight, head))
        C.note(
            f"test 4a: loss {out.loss.item():.4f}; {len(trainable)} trainable tensors (LoRA on c_attn/c_proj/"
            f"c_fc/lm_head + 1 row tensor {tuple(delta.shape)}); rows with gradient "
            f"{sum(row_has_grad)}/170 = the rows the batch reads "
            f"(prefix {sum(row_has_grad[88:])}, kit {sum(row_has_grad[:88])}); frozen tensors with grad: 0"
        )

        adapter = self.tmp / "adapter_a"
        model.eval()
        model.save_pretrained(str(adapter))
        amt_backbone.PrefixTokenizer().save_pretrained(adapter)
        with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
            shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
        rows_keys = [k for k in shapes if "trainable_tokens" in k]
        self.assertEqual([shapes[k] for k in rows_keys], [(170, pre.shape[1])])
        big = {k: s for k, s in shapes.items() if s[0] >= 55_000}  # only lm_head's LoRA B is vocab-sized: no
        self.assertEqual(list(big.values()), [(55_028, cfg.lora.r)])  # full embedding or lm_head is saved
        self.assertIn("lm_head.lora_B", next(iter(big)))
        eval_batch = collate([eval_ds[0], eval_ds[1]])
        with torch.no_grad():
            ref = model(**eval_batch).logits
        trained_rows = delta.detach().clone()
        trained_state = {k: v.clone() for k, v in get_peft_model_state_dict(model).items()}
        trained_emb = model.get_input_embeddings()
        probe = torch.tensor([ROWS + list(range(0, 55_028, 97))])
        with torch.no_grad():
            trained_view = trained_emb(probe)
        del model, opt, out, layer, delta, trained_emb
        gc.collect()

        loaded = amt_backbone.load_amt_tag_adapter(adapter, C.amt_tag_config(**self.overrides), "cpu")
        lay = token_layer(loaded)
        self.assertEqual(lay.token_indices["default"], ROWS)
        self.assertTrue(torch.equal(lay.trainable_tokens_delta["default"], trained_rows))  # 170 rows, exactly
        with torch.no_grad():
            self.assertTrue(torch.equal(loaded.get_input_embeddings()(probe), trained_view))
        state = get_peft_model_state_dict(loaded)
        self.assertEqual(set(state), set(trained_state))
        self.assertTrue(all(torch.equal(state[k], trained_state[k]) for k in state))
        # the whole forward matches once the lm_head kit rows, which are not in the adapter and get fresh init noise
        # on load (as in load_adapter), are copied over
        with torch.no_grad():
            loaded.base_model.model.lm_head.base_layer.weight[KIT] = head[KIT]
            got = loaded(**eval_batch).logits
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        C.note(
            f"test 4a: adapter reload: 170 rows and {len(state)} adapter tensors identical; logits identical "
            f"(max |diff| {float((got - ref).abs().max()):.1e})"
        )
        del loaded
        gc.collect()

    def test_b_scripts_train_one_step_and_generate(self):
        """scripts/amt/train.py (run_training, 1 step, 1 spawn worker that re-imports the script),
        then scripts/amt/generate.py on its adapter. The subprocesses inherit CUDA_VISIBLE_DEVICES=-1."""
        C.need_amt_weights()
        self.assertFalse(torch.cuda.is_available())
        run, gen, d = self.tmp / "run_b", self.tmp / "gen_b", self.data.as_posix()
        t0 = time.time()
        p = subprocess.run(
            [
                *C.PYTHON_ON_CPU,
                str(REPO_ROOT / "scripts" / "amt" / "train.py"),
                "--config",
                str(C.AMT_TAG_YAML),
                "--set",
                f"data_dir={d}",
                f"eval_data_dirs=[{d}]",
                f"output_dir={run.as_posix()}",
                "dtype=float32",
                "max_steps=1",
                "eval_steps=1",
                "save_steps=1",
                "logging_steps=1",
                "limit_eval=2",
                "gradient_accumulation_steps=1",
                "dataloader_num_workers=1",
            ],
            cwd=REPO_ROOT,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        self.assertEqual(p.returncode, 0, p.stderr[-4000:])
        self.assertIn("device: cpu", p.stderr)
        t_train = time.time() - t0
        summary = json.loads((run / "summary.json").read_bytes())
        self.assertTrue(math.isfinite(summary["train"]["train_loss"]))
        self.assertTrue(math.isfinite(summary["eval"]["eval_loss"]))
        adapter = run / "adapter"
        self.assertEqual(
            json.loads((adapter / amt_backbone.MAP_FILE).read_bytes()), json.loads(json.dumps(tt.describe()))
        )
        conf = json.loads((adapter / "adapter_config.json").read_bytes())
        self.assertEqual(conf["trainable_token_indices"], {"wte": ROWS})
        self.assertEqual(sorted(conf["target_modules"]), ["c_attn", "c_fc", "c_proj", "lm_head"])
        self.assertIn("backbone: amt-tag", (run / "train_config.yaml").read_text(encoding="utf-8"))

        t0 = time.time()
        p = subprocess.run(  # two ordinary 4-bar val windows (the tiny set holds the 1-2 s ones)
            [
                sys.executable,
                "-B",
                str(REPO_ROOT / "scripts" / "amt" / "generate.py"),
                "--adapter",
                str(adapter),
                "--segments",
                str(C.dev_data_dir() / "validation.jsonl"),
                "--index",
                "100",
                "2000",
                "--set",
                "density=5",
                "--drop",
                "genre",
                "--max-events",
                "8",
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--out",
                str(gen),
            ],
            cwd=REPO_ROOT,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        self.assertEqual(p.returncode, 0, p.stderr[-4000:])
        rows = [json.loads(line) for line in (gen / "manifest.jsonl").read_bytes().splitlines()]
        self.assertEqual([r["index"] for r in rows], [100, 2000])
        for r in rows:
            self.assertEqual((r["slots"]["density"], r["slots"]["genre"]), (5, None))
            self.assertLessEqual(r["n_gen"], 8)
            self.assertTrue((Path(r["dir"]) / "mix.mid").is_file())
            self.assertEqual((Path(r["dir"]) / "gen_drums.mid").is_file(), r["n_gen"] > 0)
        self.assertTrue(any(r["n_gen"] > 0 for r in rows))
        C.note(
            f"test 4b: scripts/amt/train.py (1 step, 1 spawn worker) {t_train:.0f} s: train loss "
            f"{summary['train']['train_loss']:.4f}, eval loss {summary['eval']['eval_loss']:.4f}, adapter with "
            f"{amt_backbone.MAP_FILE} and 170 trainable rows; scripts/amt/generate.py {time.time() - t0:.0f} s: "
            f"events {[r['n_gen'] for r in rows]} (stop {[r['stop'] for r in rows]}), slots density=5, genre=NA"
        )

    def test_c_dataloader_with_spawn_workers(self):
        cfg = C.amt_tag_config(**self.overrides)
        train_ds, eval_ds = T.build_datasets(cfg, amt_backbone.PrefixTokenizer())
        collate = PadCollator(pad_id=amt_backbone.AMT_TAG.pad_id)
        want = [collate([eval_ds[i] for i in range(j, min(j + 2, len(eval_ds)))]) for j in range(0, len(eval_ds), 2)]
        got = list(
            DataLoader(eval_ds, batch_size=2, num_workers=2, collate_fn=collate, multiprocessing_context="spawn")
        )
        self.assertEqual(len(got), len(want))
        for w, g in zip(want, got):
            self.assertEqual(set(w), set(g))
            self.assertTrue(all(torch.equal(w[k], g[k]) for k in w))
        train_batches = list(
            DataLoader(train_ds, batch_size=2, num_workers=2, collate_fn=collate, multiprocessing_context="spawn")
        )
        self.assertEqual(sum(len(b["input_ids"]) for b in train_batches), len(train_ds))
        self.assertTrue(all(torch.all(b["input_ids"][:, 0] == tt.START_ID) for b in train_batches))
        C.note(
            f"test 4c: DataLoader, 2 spawn workers: {len(got)} eval batches identical to the main process; "
            f"{len(train_ds)} training items with the prefix"
        )


if __name__ == "__main__":
    unittest.main()
