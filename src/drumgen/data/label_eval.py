"""Label a window of kit drum events with the drum_labels rules, to score generated drums against the requested tags.

    labeler = WindowLabeler(midi_root="data/raw/gigamidi/val300")        # None: constant grid from bpm / meter
    tags = labeler.label(events, song_id=seg.song_id, start=seg.start, duration_s=seg.end - seg.start,
                         bpm=seg.bpm, time_signature=seg.time_signature)

``events`` are kit AMT events (time, duration, note triplets, times relative to the window start). They become a
``drum_labels.Song`` on the song's REAL beat grid (the downbeats, beats and meter changes of the source MIDI file that
overlap the window, shifted so the window starts at 0), and the window is labelled the way ``window_labels_at`` labels a
training segment. Only the window's own hits exist, so a bar cut by the window edge counts the hits inside it, and the
fill rule sees no bars outside the window.

A 20 s window labelled alone does not always get its in-song label, so score a generated window next to
``score_window``'s ``ceiling_*`` entries: the same score for the reference drums, labelled the same way.
"""

from __future__ import annotations

import bisect
import logging
from pathlib import Path

import numpy as np

from drumgen.ar.vocab import (
    DRUM_INSTR,
    TIME_OFFSET,
    TIME_RESOLUTION,
    note_instrument,
    note_pitch,
)
from drumgen.data import drum_kit
from drumgen.data import drum_labels as dl

log = logging.getLogger("label_eval")


def events_to_hits(events: list[int]) -> list[dl.Hit]:
    """Kit drum events -> drum_labels hits. slot = articulation * N_LAYERS + layer (drum_kit.py); the velocity is the
    middle of the layer (drum_kit.LAYER_VELOCITY), so drum_labels.layer gives the layer back. Notes that are not
    in-vocabulary kit ids are ignored."""
    hits = []
    for t, n in zip(events[0::3], events[2::3]):
        if note_instrument(n) != DRUM_INSTR or not drum_kit.is_kit_slot(note_pitch(n)):
            continue
        art, lay = drum_kit.decode_slot(note_pitch(n))
        hits.append(dl.Hit((t - TIME_OFFSET) / TIME_RESOLUTION, art, dl.role(art), drum_kit.LAYER_VELOCITY[lay]))
    hits.sort(key=lambda h: h.t)
    return hits


def constant_grid(duration_s: float, bpm: float, time_signature: str) -> dict:
    """A grid with no tempo or meter change, starting at 0 (the fallback without the source MIDI file)."""
    num, den = (int(v) for v in time_signature.split("/"))
    beat = 60.0 / bpm * 4 / den
    bar = beat * num
    n_bars = int(duration_s / bar) + 2  # one past the window end, so the last bar of the window has its end
    return {
        "downbeats": np.arange(n_bars) * bar,
        "beats": np.arange(n_bars * num) * beat,
        "ts_changes": [(0.0, num, den)],
        "kind": "constant",
    }


def window_grid(song: dl.Song, t0: float, t1: float) -> dict:
    """The part of a song's beat grid that overlaps [t0, t1) seconds, shifted so that t0 becomes 0.

    Kept: the downbeat that starts the bar containing t0 (it can lie before the window) up to the first downbeat at or
    after t1 (the end of the window's last bar), the beats between them, and the meter changes up to there with the
    one in force at the first kept downbeat. Times before the window are negative.
    """
    db = [float(x) for x in song.downbeats]
    if not db:
        return {"downbeats": np.zeros(0), "beats": np.zeros(0), "ts_changes": [], "kind": "midi"}
    i0 = max(0, bisect.bisect_right(db, t0 + 1e-6) - 1)
    i1 = min(len(db) - 1, bisect.bisect_left(db, t1 - 1e-6))
    keep = db[i0 : i1 + 1]
    beats = [float(b) - t0 for b in song.beats if keep[0] - 1e-6 <= b <= keep[-1] + 1e-6]
    ts = sorted(song.ts_changes)
    before = [c for c in ts if c[0] <= keep[0] + 1e-6]
    ts = ([before[-1]] if before else []) + [c for c in ts if keep[0] + 1e-6 < c[0] <= keep[-1] + 1e-6]
    return {
        "downbeats": np.array([d - t0 for d in keep]),
        "beats": np.array(beats),
        "ts_changes": [(c[0] - t0, c[1], c[2]) for c in ts],
        "kind": "midi",
    }


def label_events(events: list[int], grid: dict, duration_s: float) -> dict:
    """Prompt tags of a window of kit drum events on a grid from window_grid / constant_grid (window = [0,
    duration_s))."""
    song = dl.Song("window", events_to_hits(events), grid["downbeats"], grid["beats"], grid["ts_changes"], duration_s)
    return dl.window_labels_at(dl.song_labels(song), 0.0, duration_s)


class WindowLabeler:
    """Labels windows of drum events on the real grid of their source MIDI file (``song_id`` = the file's stem).

    midi_root: a directory searched recursively for ``<song_id>.mid`` / ``.midi``. None, or a song that is not found
    or cannot be read, falls back to a constant grid from bpm and time_signature (a warning, once per song). The kind
    of grid used for the last window is in ``last_grid``.
    """

    def __init__(self, midi_root: str | Path | None = None, cache_songs: int = 4):
        self.midi_root = Path(midi_root) if midi_root else None
        self._index: dict[str, Path] | None = None
        self._cache: dict[str, dl.Song | None] = {}
        self._cache_songs = cache_songs
        self._warned: set[str] = set()
        self.last_grid = "constant"
        if self.midi_root is None:
            log.warning(
                "no --midi-root: labelling on a constant grid from bpm and time_signature. Tempo and meter "
                "changes and windows off the bar lines are not followed, so the realized tags are less reliable."
            )
        elif not self.midi_root.is_dir():
            raise FileNotFoundError(f"--midi-root {self.midi_root} is not a directory")

    def _find(self, song_id: str) -> Path | None:
        if self._index is None:
            self._index = {}
            for pat in ("*.mid", "*.midi"):
                for p in sorted(self.midi_root.rglob(pat)):
                    self._index.setdefault(p.stem, p)
        return self._index.get(song_id)

    def _song(self, song_id: str) -> dl.Song | None:
        if song_id not in self._cache:
            path = self._find(song_id)
            song = None
            if path is None:
                self._warn(song_id, f"no MIDI file '{song_id}.mid' under {self.midi_root}")
            else:
                try:
                    song = dl.load_song(str(path))
                except Exception as e:  # noqa: BLE001  one unreadable file must not stop an evaluation
                    self._warn(song_id, f"cannot read {path}: {e}")
            if len(self._cache) >= self._cache_songs:
                self._cache.pop(next(iter(self._cache)))
            self._cache[song_id] = song
        return self._cache[song_id]

    def _warn(self, song_id: str, msg: str) -> None:
        if song_id not in self._warned:
            self._warned.add(song_id)
            log.warning("%s: %s; using a constant grid for this song", song_id, msg)

    def grid(self, song_id: str, start: float, duration_s: float, bpm: float, time_signature: str) -> dict:
        song = self._song(song_id) if self.midi_root else None
        g = window_grid(song, start, start + duration_s) if song else constant_grid(duration_s, bpm, time_signature)
        self.last_grid = g["kind"]
        return g

    def label(
        self, events: list[int], *, song_id: str, start: float, duration_s: float, bpm: float, time_signature: str
    ) -> dict:
        return label_events(events, self.grid(song_id, start, duration_s, bpm, time_signature), duration_s)


def score_window(
    requested: dict,
    gen: list[int],
    ref: list[int] | None,
    labeler: WindowLabeler,
    *,
    song_id: str,
    start: float,
    duration_s: float,
    bpm: float,
    time_signature: str,
    keys: tuple[str, ...] = dl.CONTROL_KEYS,
) -> dict[str, float]:
    """Score the requested tags of one window.

    match_<key>: 1 when the generated drums get the requested value, else 0. A realized None (no value for that
    window) is a miss. absdiff_<key>: |realized - requested| for integer tags with an integer realized value.
    ceiling_<key> / ceiling_absdiff_<key>: the same for the reference drums, labelled on their own the same way: the
    best a perfect model can be expected to reach. Read match_<key> next to ceiling_<key>.
    """
    kw = {"song_id": song_id, "start": start, "duration_s": duration_s, "bpm": bpm, "time_signature": time_signature}
    todo = [k for k in keys if k in requested]
    out: dict[str, float] = {}
    if not todo:
        return out
    realized = {"match_": ("absdiff_", labeler.label(gen, **kw))}
    if ref:
        realized["ceiling_"] = ("ceiling_absdiff_", labeler.label(ref, **kw))
    for hit_name, (diff_name, tags) in realized.items():
        for k in todo:
            out[hit_name + k] = float(tags.get(k) == requested[k])
            if isinstance(requested[k], int) and isinstance(tags.get(k), int):
                out[diff_name + k] = float(abs(tags[k] - requested[k]))
    return out
