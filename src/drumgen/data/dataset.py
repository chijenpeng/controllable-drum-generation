"""PyTorch dataset over built segments with on-the-fly augmentation."""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from drumgen.ar.backbone import get_backbone
from drumgen.ar.vocab import LLAMA_EOS_ID
from drumgen.data.prompt import format_caption_prompt, format_prompt, sample_prompt
from drumgen.data.segment import Segment
from drumgen.data.sequence import IGNORE_INDEX, Mode, build_training_sequence


def read_segments(path: str | Path) -> list[Segment]:
    with open(path) as f:
        return [Segment.from_dict(json.loads(line)) for line in f if line.strip()]


def select_segments(segments: Sequence[Segment], per_song: int = 1, max_songs: int | None = None) -> list[Segment]:
    """Deterministic evaluation subset spread across songs.

    Test files are ordered by song, so "the first n segments" covers only a few
    songs.  This picks ``per_song`` segments per song at evenly spaced positions
    (skipping the very first and last window when possible) from ``max_songs``
    songs evenly spaced over the file (all songs by default).
    """
    by_song: dict[str, list[Segment]] = {}
    for seg in segments:
        by_song.setdefault(seg.song_id, []).append(seg)
    songs = list(by_song)
    if max_songs and max_songs < len(songs):
        idx = sorted(set(np.linspace(0, len(songs) - 1, max_songs).round().astype(int).tolist()))
        songs = [songs[i] for i in idx]
    out: list[Segment] = []
    for song in songs:
        segs = by_song[song]
        if per_song >= len(segs):
            out.extend(segs)
            continue
        pos = sorted(set(np.linspace(0, len(segs) - 1, per_song + 2)[1:-1].round().astype(int).tolist()))
        out.extend(segs[i] for i in pos)
    return out


def write_segments(path: str | Path, segments: list[Segment]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(s.to_dict(), separators=(",", ":")) + "\n" for s in segments)


def line_offsets(path: str | Path) -> np.ndarray:
    """Byte offsets of the non-empty lines of a text file."""
    offsets = []
    pos = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                offsets.append(pos)
            pos += len(line)
    return np.asarray(offsets, dtype=np.int64)


class LazySegments(Sequence):
    """Read-only view over one or more segment JSONL files, parsed on access.

    Only byte offsets are kept in memory (8 bytes per segment), so datasets of
    hundreds of thousands of segments stay small and DataLoader workers do not
    duplicate a large Python object graph.  Files can be repeated (``rep``) and
    the view can be shuffled or truncated without touching the data.
    """

    def __init__(self, files: list[tuple[str | Path, int]] | None = None):
        self.paths: list[str] = []
        self._offsets: list[np.ndarray] = []
        parts = []
        for path, rep in files or []:
            fid = len(self.paths)
            off = line_offsets(path)
            self.paths.append(str(path))
            self._offsets.append(off)
            ids = np.stack([np.full(len(off), fid, dtype=np.int64), np.arange(len(off), dtype=np.int64)], axis=1)
            parts.extend([ids] * max(int(rep), 0))
        self.index = np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int64)
        self._handles: dict[int, object] = {}
        self._pid = os.getpid()

    @classmethod
    def from_file(cls, path: str | Path) -> LazySegments:
        return cls([(path, 1)])

    def _view(self, index: np.ndarray) -> LazySegments:
        new = LazySegments.__new__(LazySegments)
        new.paths, new._offsets, new.index = self.paths, self._offsets, index
        new._handles, new._pid = {}, os.getpid()
        return new

    def __add__(self, other: LazySegments) -> LazySegments:
        new = LazySegments.__new__(LazySegments)
        new.paths = self.paths + other.paths
        new._offsets = self._offsets + other._offsets
        shifted = other.index.copy()
        shifted[:, 0] += len(self.paths)
        new.index = np.concatenate([self.index, shifted])
        new._handles, new._pid = {}, os.getpid()
        return new

    def shuffled(self, seed: int) -> LazySegments:
        """Same permutation as ``random.Random(seed).shuffle`` applied to a list of this length."""
        perm = list(range(len(self.index)))
        random.Random(seed).shuffle(perm)
        return self._view(self.index[perm])

    def head(self, n: int) -> LazySegments:
        return self._view(self.index[:n])

    def spread(self, n: int) -> LazySegments:
        """n segments evenly spaced over the whole view (the middle of each of n equal chunks; all if n >= len).

        Files list a song's windows together, so ``head`` covers only the first few songs; this covers the file.
        Deterministic: no seed.
        """
        total = len(self.index)
        if n >= total:
            return self._view(self.index)
        if n <= 0:
            return self._view(self.index[:0])
        return self._view(self.index[(2 * np.arange(n) + 1) * total // (2 * n)])

    def select_song_fraction(
        self,
        fraction: float,
        seed: int = 0,
        manifest_path: str | Path | None = None,
    ) -> LazySegments:
        """Select all segments from a reproducible fraction of unique songs.

        A manifest makes the exact split auditable and reusable across model
        seeds.  Selection happens at song level, preventing windows from the
        same song from leaking between included and excluded subsets.
        """
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")

        song_ids = [self[i].song_id for i in range(len(self))]
        available = sorted(set(song_ids))
        manifest = Path(manifest_path) if manifest_path else None
        if manifest and manifest.is_file():
            saved = json.loads(manifest.read_text())
            if not np.isclose(float(saved["fraction"]), fraction):
                raise ValueError(f"manifest fraction {saved['fraction']} does not match requested {fraction}")
            selected = set(saved["selected_song_ids"])
            missing = selected.difference(available)
            if missing:
                raise ValueError(f"manifest contains {len(missing)} songs absent from the dataset")
        else:
            shuffled = list(available)
            random.Random(seed).shuffle(shuffled)
            count = max(1, int(round(len(shuffled) * fraction)))
            selected = set(shuffled[:count])
            if manifest:
                manifest.parent.mkdir(parents=True, exist_ok=True)
                manifest.write_text(
                    json.dumps(
                        {
                            "fraction": fraction,
                            "selection_seed": seed,
                            "total_songs": len(available),
                            "selected_songs": len(selected),
                            "selected_song_ids": sorted(selected),
                        },
                        indent=2,
                    )
                    + "\n"
                )

        keep = np.fromiter((song in selected for song in song_ids), dtype=bool, count=len(song_ids))
        return self._view(self.index[keep])

    def __len__(self) -> int:
        return len(self.index)

    def _handle(self, fid: int):
        if self._pid != os.getpid():  # forked DataLoader worker: never share file positions
            self._handles, self._pid = {}, os.getpid()
        h = self._handles.get(fid)
        if h is None:
            h = self._handles[fid] = open(self.paths[fid], "rb")  # noqa: SIM115
        return h

    def __getitem__(self, i):  # type: ignore[override]
        if isinstance(i, slice):
            return self._view(self.index[i])
        fid, line = self.index[i]
        h = self._handle(int(fid))
        h.seek(int(self._offsets[fid][line]))
        return Segment.from_dict(json.loads(h.readline()))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state


@dataclass
class AugmentConfig:
    instr_drop_prob: float = 0.5  # probability of conditioning on a random subset of instruments
    attr_drop_prob: float = 0.3
    task_only_prob: float = 0.15
    # structured (tag JSON) | task_only | caption (prose only) | caption+tags (JSON with a "description") | mixed
    prompt_style: str = "structured"
    prompt_mix: dict[str, float] | None = None  # mixed: weights of tags / caption / both (default 0.25 / 0.5 / 0.25)
    caption_drop_prob: float = 0.3  # attribute dropout of load-time captions (train only)
    mode: Mode = "anticipate"
    max_length: int = 2048
    backbone: str = "midi-llm"  # see drumgen.ar.backbone
    append_eos: bool = True
    max_midi_tokens: int | None = None  # cap on the AMT part, independent of the prompt


class SegmentDataset(Dataset):
    """Yields ``{"input_ids", "labels"}`` lists for the HF ``Trainer``."""

    def __init__(self, segments: Sequence[Segment], tokenizer, cfg: AugmentConfig, seed: int = 0, train: bool = True):
        self.segments = segments
        self.tok = tokenizer
        self.cfg = cfg
        self.train = train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.segments)

    def _rng(self, idx: int) -> random.Random:
        # deterministic per (epoch-independent) index at eval time, fresh at train time
        return random.Random() if self.train else random.Random(self.seed * 1_000_003 + idx)

    def __getitem__(self, idx: int) -> dict:
        seg = self.segments[idx]
        rng = self._rng(idx)

        instruments = sorted(seg.controls)
        keep_always = [i for i in instruments if i == 128]  # source drums of edit / infill tasks
        droppable = [i for i in instruments if i != 128]
        if self.train and len(droppable) > 1 and rng.random() < self.cfg.instr_drop_prob:
            k = rng.randint(1, len(droppable) - 1)
            droppable = rng.sample(droppable, k)
        instruments = sorted(keep_always + droppable)
        controls = [t for i in instruments for t in seg.controls[i]]
        classes = [seg.instr_classes.get(i, "Unknown") for i in instruments]

        backbone = get_backbone(self.cfg.backbone)
        kept = [i for i in instruments if i != 128]
        prompt_ids = self._prompt_ids(seg, classes, rng, kept) if backbone.text_prompt else []
        input_ids, labels = build_training_sequence(
            prompt_ids,
            seg.drums,
            controls,
            seg.end_ticks,
            mode=self.cfg.mode,
            eos_id=backbone.eos_id if self.cfg.append_eos else None,
            offset=backbone.offset,
            max_midi_tokens=self.cfg.max_midi_tokens,
        )
        if len(input_ids) > self.cfg.max_length:
            input_ids, labels = input_ids[: self.cfg.max_length], labels[: self.cfg.max_length]
        return {"input_ids": input_ids, "labels": labels}

    def _caption_prompt(self, seg: Segment, classes: list[str], rng: random.Random, kept: list[int]) -> str | None:
        """Prompt for the caption styles, or None to fall back to the tag JSON (edit tasks, no caption data)."""
        cfg = self.cfg
        task = seg.tags.get("task", "generate drums")
        if task != "generate drums" or (seg.caption_facts is None and seg.caption is None):
            return None
        if self.train and rng.random() < cfg.task_only_prob:  # first, exactly as sample_prompt does
            return format_prompt(tags={"task": task})
        if cfg.prompt_style == "mixed":
            mix = cfg.prompt_mix or {"caption": 0.5, "both": 0.25, "tags": 0.25}
            fmt = rng.choices(list(mix), [mix[k] for k in mix])[0]
        else:
            fmt = {"caption": "caption", "caption+tags": "both"}[cfg.prompt_style]
        caption = None
        if fmt != "tags":
            if seg.caption_facts is not None:  # fresh phrasing and dropout every epoch, only the kept instruments
                from drumgen.captions.compose import compose_for_training

                caption = compose_for_training(
                    seg.tags,
                    seg.bpm,
                    seg.time_signature,
                    seg.caption_facts,
                    rng,
                    kept_programs=set(kept),
                    drop_prob=cfg.caption_drop_prob if self.train else 0.0,
                )
            else:
                caption = seg.caption
        if fmt == "caption":
            return format_caption_prompt(caption)
        if self.train:
            return sample_prompt(
                tempo=seg.bpm,
                time_signature=seg.time_signature,
                instruments=classes,
                rng=rng,
                attr_drop_prob=cfg.attr_drop_prob,
                task_only_prob=0.0,
                tags=seg.tags,
                description=caption,
            )
        return format_prompt(
            tempo=seg.bpm, time_signature=seg.time_signature, instruments=classes, tags=seg.tags, description=caption
        )

    def _prompt_ids(
        self, seg: Segment, classes: list[str], rng: random.Random, kept: list[int] | None = None
    ) -> list[int]:
        if self.cfg.prompt_style in ("caption", "caption+tags", "mixed"):
            prompt = self._caption_prompt(seg, classes, rng, kept or [])
            if prompt is not None:
                return self.tok(prompt, add_special_tokens=True)["input_ids"]
        if self.cfg.prompt_style == "task_only":
            prompt = format_prompt(tags={"task": seg.tags.get("task", "generate drums")})
        elif self.train:
            prompt = sample_prompt(
                tempo=seg.bpm,
                time_signature=seg.time_signature,
                instruments=classes,
                rng=rng,
                attr_drop_prob=self.cfg.attr_drop_prob,
                task_only_prob=self.cfg.task_only_prob,
                tags=seg.tags,
            )
        else:
            prompt = format_prompt(tempo=seg.bpm, time_signature=seg.time_signature, instruments=classes, tags=seg.tags)
        return self.tok(prompt, add_special_tokens=True)["input_ids"]


class PadCollator:
    """Right-pad a batch of variable-length examples."""

    def __init__(self, pad_id: int = LLAMA_EOS_ID):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), IGNORE_INDEX, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
