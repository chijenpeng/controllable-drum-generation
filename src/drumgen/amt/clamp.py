"""AMT-CLaMP: AMT-Tag (AMT-medium + 12-id tag prefix) with the 8 drum tags given as a CLaMP 3 text vector.

Everything is AMT-Tag except how the drum tags reach the model:

    AMT-Tag    slots 3-11 hold one learned id per drum tag value (genre at slot 7 stays an id in both)
    AMT-CLaMP  the 8 drum-tag slots always get their NA embedding, plus  W_slot @ v,
               v = standardised CLaMP 3 vector of the English sentence of the tags that were kept

The tokenizer, the dataset, the 30 % per-field dropout and the 15 % task-only examples are AMT-Tag's own, so both runs
see the same tags on the same examples. The kept tags are read back from the 12 prefix ids, turned into the sentence
(``label_sentence``), and looked up in a cache that the frozen CLaMP 3 text encoder fills on first use. ``W_slot``
(8 x 768 -> 1024) starts at zero, so step 0 is AMT-Tag with all drum tags NA. v is standardised with the mean/std of a
3,371-sentence table (clamp3_std.npz); in a pilot this raised the intensity control correlation from 0.09 to 0.61.

The projection is a submodule of the PEFT model (so the Trainer optimises it) but not part of the adapter:
``ProjCheckpointCallback`` writes ``text_proj.pt`` into every checkpoint and restores the best one at the end.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from drumgen.amt import tag_tokens as tt

HERE = Path(__file__).resolve().parent

#: prefix positions of the 8 drum tags (slot 7 is genre and is left alone)
DRUM_POS = tuple(i for i, s in enumerate(tt.SLOTS) if s in tt.TAGS)
assert len(DRUM_POS) == 8 and tt.SLOTS[7] == "genre"
DRUM_SLOTS = tuple(tt.SLOTS[i] for i in DRUM_POS)
NA_DRUM_IDS = tuple(tt.NA_IDS[s] for s in DRUM_SLOTS)
PROJ_FILE = "text_proj.pt"

# --- tags -> sentence ---
SCHEMA_ORDER = ("groove", "density", "intensity", "fills", "crashes", "timekeeper", "subdivision", "feel")
PHRASES: dict[str, dict] = {
    "density": {1: "very sparse", 2: "sparse", 3: "moderately busy", 4: "busy", 5: "very busy"},
    "intensity": {1: "very soft", 2: "soft", 3: "medium", 4: "loud", 5: "very loud"},
    "fills": {1: "no drum fills", 2: "an occasional drum fill", 3: "drum fills"},
    "crashes": {1: "no crash cymbals", 2: "a few crash cymbals", 3: "many crash cymbals"},
    "timekeeper": {
        "hihat": "keeping time on the closed hi-hat",
        "open_hh": "keeping time on the open hi-hat",
        "ride": "keeping time on the ride cymbal",
        "crash": "keeping time on the crash cymbal",
        "tom": "keeping time on the toms",
        "none": "with no cymbal keeping time",
    },
    "groove": {"straight": "straight", "shuffle": "shuffle", "swing": "swing", "triplet": "triplet-feel"},
    "subdivision": {"quarter": "in quarter notes", "8th": "in eighth notes", "16th": "in sixteenth notes"},
    "feel": {"normal": "with a normal backbeat", "half-time": "with a half-time feel"},
}


def label_sentence(labels: dict) -> str:
    lead, rest = [], []
    for key in SCHEMA_ORDER:
        if labels.get(key) is None:
            continue
        phrase = PHRASES[key].get(labels[key])
        if phrase is None:
            rest.append(f"{key} {labels[key]}".replace("_", " "))
        elif key in ("groove", "density", "intensity"):
            lead.append(phrase)
        else:
            rest.append(phrase)
    head = (", ".join(lead) + " drums") if lead else "drums"
    return head + (", " + ", ".join(rest) if rest else "")


def drum_tags_of(prefix_ids) -> dict:
    """The drum tags kept in one 12-id prefix (NA slots left out)."""
    vals = tt.ids_to_values(prefix_ids)
    return {k: vals[k] for k in tt.TAGS if vals[k] is not None}


# --- CLaMP 3 text encoder with a sentence cache ---
C2_WEIGHTS = (
    "weights_clamp3_c2_h_size_768_t_model_FacebookAI_xlm-roberta-base_t_length_128_a_size_768"
    "_a_layers_12_a_length_128_s_size_768_s_layers_12_p_size_64_p_length_512.pth"
)


class SentenceVectors:
    """sentence -> standardised 768-d CLaMP 3 vector (float32, CPU), encoded once and cached.

    ``cache_path`` (optional .npz) is read at start and written by ``save()``; precomputing it before
    training (``warm()``) keeps the encoder out of the training loop entirely."""

    def __init__(
        self,
        clamp3_code: str | Path,
        std_file: str | Path = HERE / "clamp3_std.npz",
        cache_path: str | Path | None = None,
        device: str | None = None,
    ):
        self.code_dir = Path(clamp3_code)
        z = np.load(std_file)
        self.mean, self.std = z["mean"].astype(np.float32), z["std"].astype(np.float32)
        self.cache: dict[str, np.ndarray] = {}
        self.cache_path = Path(cache_path) if cache_path else None
        if self.cache_path and self.cache_path.is_file():
            c = np.load(self.cache_path, allow_pickle=False)
            self.cache = dict(zip(c["sentences"].tolist(), c["vectors"].astype(np.float32)))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._enc = None

    def _encoder(self):
        if self._enc is None:
            sys.path.insert(0, str(self.code_dir))
            try:
                import config as c3cfg  # type: ignore
                import utils as c3utils  # type: ignore
            finally:
                sys.path.pop(0)
            from transformers import AutoTokenizer, BertConfig

            cfg = c3cfg
            audio = BertConfig(
                vocab_size=1,
                hidden_size=cfg.AUDIO_HIDDEN_SIZE,
                num_hidden_layers=cfg.AUDIO_NUM_LAYERS,
                num_attention_heads=cfg.AUDIO_HIDDEN_SIZE // 64,
                intermediate_size=cfg.AUDIO_HIDDEN_SIZE * 4,
                max_position_embeddings=cfg.MAX_AUDIO_LENGTH,
            )
            symb = BertConfig(
                vocab_size=1,
                hidden_size=cfg.M3_HIDDEN_SIZE,
                num_hidden_layers=cfg.PATCH_NUM_LAYERS,
                num_attention_heads=cfg.M3_HIDDEN_SIZE // 64,
                intermediate_size=cfg.M3_HIDDEN_SIZE * 4,
                max_position_embeddings=cfg.PATCH_LENGTH,
            )
            model = c3utils.CLaMP3Model(
                audio_config=audio,
                symbolic_config=symb,
                text_model_name=cfg.TEXT_MODEL_NAME,
                hidden_size=cfg.CLAMP3_HIDDEN_SIZE,
                load_m3=False,
            )
            ckpt = torch.load(self.code_dir / C2_WEIGHTS, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model"])
            self._enc = (
                model.to(self.device).eval(),
                AutoTokenizer.from_pretrained(cfg.TEXT_MODEL_NAME),
                cfg.MAX_TEXT_LENGTH,
            )
        return self._enc

    @torch.no_grad()
    def encode(self, sentences: list[str], batch_size: int = 256) -> None:
        todo = [s for s in dict.fromkeys(sentences) if s not in self.cache]
        if not todo:
            return
        model, tok, L = self._encoder()
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            enc = tok(chunk, padding="max_length", truncation=True, max_length=L, return_tensors="pt")
            v = model.get_text_features(
                text_inputs=enc["input_ids"].to(self.device),
                text_masks=enc["attention_mask"].to(self.device),
                get_global=True,
            )
            v = v.float().cpu().numpy().reshape(len(chunk), -1)
            for s, x in zip(chunk, (v - self.mean) / self.std):
                self.cache[s] = x.astype(np.float32)

    def __call__(self, sentence: str) -> np.ndarray:
        if sentence not in self.cache:
            self.encode([sentence])
        return self.cache[sentence]

    def warm(self, tag_dicts) -> int:
        """Encode every sentence that the tag dropout can make from these tag dicts (all subsets of each)."""
        from itertools import combinations

        sents = set()
        uniq = {tuple(sorted((k, v) for k, v in t.items() if k in tt.TAGS and v is not None)) for t in tag_dicts}
        for items in uniq:
            for r in range(1, len(items) + 1):
                for sub in combinations(items, r):
                    sents.add(label_sentence(dict(sub)))
        self.encode(sorted(sents))
        return len(sents)

    def save(self) -> None:
        if self.cache_path:
            keys = sorted(self.cache)
            np.savez(
                self.cache_path,
                sentences=np.array(keys),
                vectors=np.stack([self.cache[k] for k in keys]).astype(np.float16),
            )


# --- the projection and the embedding hook ---
class TextProj(nn.Module):
    """8 zero-initialised maps 768 -> hidden, one per drum-tag slot."""

    def __init__(self, hidden: int, dim: int = 768):
        super().__init__()
        self.proj = nn.Linear(dim, len(DRUM_POS) * hidden)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.hidden = hidden

    def forward(self, v: torch.Tensor) -> torch.Tensor:  # (B, 768) -> (B, 8, hidden)
        return self.proj(v).view(v.shape[0], len(DRUM_POS), self.hidden)


def attach(model, vectors: SentenceVectors) -> TextProj:
    """Add ``text_proj`` to the (PEFT) model and hook its input embedding (call after wrap_lora_amt_tag)."""
    emb_module = model.get_input_embeddings()
    hidden = emb_module.weight.shape[1] if hasattr(emb_module, "weight") else model.config.n_embd
    tp = TextProj(hidden).to(next(model.parameters()).device)
    model.text_proj = tp  # registered submodule: the Trainer's optimizer picks it up
    na = torch.tensor(NA_DRUM_IDS)
    pos = list(DRUM_POS)

    def hook(module, args, output):
        ids = args[0]
        if ids.dim() != 2 or ids.shape[1] < tt.N_PREFIX:
            return None  # a KV-cache step: no prefix in this call
        rows = (ids[:, 0] == tt.START_ID).nonzero().flatten().tolist()
        if not rows:
            return None
        vecs = []
        for r in rows:
            tags = drum_tags_of(ids[r, : tt.N_PREFIX].tolist())
            vecs.append(vectors(label_sentence(tags)) if tags else np.zeros(768, np.float32))
        v = torch.tensor(np.stack(vecs), device=output.device)
        add = tp(v).to(output.dtype)  # (R, 8, hidden)
        na_emb = module(na.to(ids.device).unsqueeze(0).expand(len(rows), -1))  # recursion-safe: <12 ids
        out = output.clone()
        r_idx = torch.tensor(rows, device=output.device)
        out[r_idx.unsqueeze(1), torch.tensor(pos, device=output.device).unsqueeze(0)] = na_emb + add
        return out

    model._text_hook = emb_module.register_forward_hook(hook)
    return tp


def save_proj(tp: TextProj, directory: str | Path) -> None:
    Path(directory).mkdir(parents=True, exist_ok=True)
    torch.save(tp.state_dict(), Path(directory) / PROJ_FILE)


def load_proj(tp: TextProj, directory: str | Path) -> None:
    tp.load_state_dict(torch.load(Path(directory) / PROJ_FILE, map_location="cpu", weights_only=True))


def make_callback(tp: TextProj):
    from transformers import TrainerCallback

    class ProjCheckpointCallback(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            save_proj(tp, Path(args.output_dir) / f"checkpoint-{state.global_step}")

        def on_train_end(self, args, state, control, **kw):
            best = state.best_model_checkpoint
            if best and (Path(best) / PROJ_FILE).is_file():
                load_proj(tp, best)
                print(f"text_proj restored from {best}", flush=True)

    return ProjCheckpointCallback()


def load_amt_clamp(adapter_dir, cfg, vectors: SentenceVectors, device: str | None = None):
    """The AMT-Tag loader plus the trained projection and the hook (for generation and evaluation)."""
    from drumgen.amt import backbone as amt_backbone

    model = amt_backbone.load_amt_tag_adapter(adapter_dir, cfg, device)
    tp = attach(model, vectors)
    load_proj(tp, adapter_dir)
    tp.to(next(model.parameters()).device)
    model.eval()
    return model


def describe() -> dict:
    return {"drum_positions": list(DRUM_POS), "drum_slots": list(DRUM_SLOTS), "na_ids": list(NA_DRUM_IDS)}


if __name__ == "__main__":
    print(json.dumps(describe()))
