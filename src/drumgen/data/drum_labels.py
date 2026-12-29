"""Drum control labels (the 8 drum tags) computed from a MIDI drum part. Rules: docs/drum_labels.md.

Labels are computed on the song's real bars (pretty_midi downbeats follow every tempo and meter change), once per
song, and then cut into windows:

    sl = song_labels(load_song(path))                  # once per song
    tags = window_labels_at(sl, seg.start, seg.end)    # a window in seconds, e.g. a training segment
    tags = window_labels(sl, i0, i1)                   # a window of whole bars, e.g. from bar_windows(sl["bars"])

load_song reads a file the way the tokenizer does (all tracks merged, every drum note-on kept), so the labels
describe the same drum hits as the tokens.
Prompt tags (None = leave the field out): groove, fills, density, intensity, crashes, timekeeper, subdivision, feel.
"""

from __future__ import annotations

import bisect
import io
from collections import Counter
from dataclasses import dataclass

import mido
import numpy as np
import pretty_midi

# ---- drum mapping: the same tables as drum_kit.py --------------------------------------------------------
SOURCE_TO_ART = {
    35: "kick",
    36: "kick",
    38: "snare",
    40: "snare",
    37: "snare_xstick",
    44: "hh_pedal",
    42: "hh_closed_edge",
    22: "hh_closed_edge",
    46: "hh_open_bow",
    26: "hh_open_edge",
    51: "ride_bow",
    53: "ride_bell",
    59: "ride_edge",
    49: "crash1_edge",
    57: "crash2_edge",
    55: "splash",
    52: "china",
    50: "tom1",
    48: "tom1",
    47: "tom2",
    45: "tom2",
    43: "tom3",
    41: "tom4",
    58: "tom3",
}
GMD_SOURCE_TO_ART = {
    **SOURCE_TO_ART,
    40: "snare",
    42: "hh_closed_bow",
    22: "hh_closed_edge",
    46: "hh_open_bow",
    26: "hh_open_edge",
    49: "crash1_bow",
    55: "crash1_edge",
    57: "crash2_bow",
    52: "crash2_edge",
    51: "ride_bow",
    59: "ride_edge",
    53: "ride_bell",
    48: "tom1",
    50: "tom1",
    45: "tom2",
    47: "tom2",
    43: "tom3",
    58: "tom3",
}
TK_CLOSED = {"hh_closed_bow", "hh_closed_edge", "hh_pedal"}
TK_OPEN = {"hh_open_bow", "hh_open_edge"}
TK_RIDE = {"ride_bow", "ride_edge", "ride_bell"}
TOMS = {"tom1", "tom2", "tom3", "tom4"}
CRASHES = {"crash1_bow", "crash1_edge", "crash2_bow", "crash2_edge", "china", "splash"}


def role(art: str) -> str:
    """kick / snare (incl. rim and cross-stick) / hh / ohh / ride / crash (incl. china, splash) / tom / other."""
    if art == "kick":
        return "kick"
    if art in ("snare", "snare_rim", "snare_xstick"):
        return "snare"
    if art in TK_CLOSED:
        return "hh"
    if art in TK_OPEN:
        return "ohh"
    if art in TK_RIDE:
        return "ride"
    if art in CRASHES:
        return "crash"
    if art in TOMS:
        return "tom"
    return "other"


# ---- songs and bars -------------------------------------------------------------------------------------------------
@dataclass
class Hit:
    t: float  # onset (s)
    art: str  # kit articulation, as drum_kit.py
    role: str
    vel: int


@dataclass
class Song:
    path: str
    hits: list[Hit]  # drum hits, sorted by onset
    downbeats: np.ndarray  # pretty_midi downbeats (s)
    beats: np.ndarray  # pretty_midi beats (s)
    ts_changes: list[tuple[float, int, int]]  # (time, numerator, denominator)
    end: float  # end of the file (s)


def _read_like_repo(path: str) -> tuple[mido.MidiTrack, pretty_midi.PrettyMIDI]:
    """Read a MIDI file the way the tokenizer does: AMT's midi_to_compound plays it with mido, all tracks merged.

    pretty_midi alone differs in two ways:
    - it reads tempo and meter events from track 0 only; many files keep them on another track, and then its clock
      is off by seconds to minutes;
    - it drops a note whose note-off is on the same tick as its note-on; some files write every drum hit that way.
    So the tracks are merged into one before pretty_midi reads the file. Returns (merged track, PrettyMIDI of it).
    """
    mid = mido.MidiFile(path)
    merged = mido.MidiFile(type=0, ticks_per_beat=mid.ticks_per_beat)
    merged.tracks.append(mido.merge_tracks(mid.tracks))
    buf = io.BytesIO()
    merged.save(file=buf)
    buf.seek(0)
    return merged.tracks[0], pretty_midi.PrettyMIDI(buf)


def _drum_hits(track: mido.MidiTrack, pm: pretty_midi.PrettyMIDI, table: dict) -> list[Hit]:
    """Every note-on on MIDI channel 10 whose pitch is in the kit table, on pm's clock (as the tokens).

    If the last hits come after pretty_midi's end time (zero-length notes at the very end), a padding note keeps
    pm's beat grid running up to them.
    """
    hits, tick = [], 0
    for m in track:
        tick += m.time
        if m.type == "note_on" and m.velocity > 0 and m.channel == 9 and m.note in table:
            art = table[m.note]
            hits.append(Hit(float(pm.tick_to_time(tick)), art, role(art), m.velocity))
    hits.sort(key=lambda h: h.t)
    if hits and hits[-1].t >= pm.get_end_time():
        pad = pretty_midi.Instrument(0, is_drum=True)
        pad.notes.append(pretty_midi.Note(1, 36, hits[-1].t, hits[-1].t + 1e-3))
        pm.instruments.append(pad)
    return hits


def load_song(path: str, *, gmd: bool = False) -> Song:
    """Read the drum hits and the beat grid of one MIDI file, as the tokenizer reads it (_read_like_repo).
    gmd=True maps the drums as --kit-source gmd does."""
    track, pm = _read_like_repo(path)
    hits = _drum_hits(track, pm, GMD_SOURCE_TO_ART if gmd else SOURCE_TO_ART)
    ts = [(float(x.time), int(x.numerator), int(x.denominator)) for x in pm.time_signature_changes]
    return Song(path, hits, pm.get_downbeats(), pm.get_beats(), ts, float(pm.get_end_time()))


def meter_at(song: Song, t: float) -> tuple[int, int]:
    num, den = 4, 4
    for time, n, d in song.ts_changes:
        if time <= t + 1e-6:
            num, den = n, d
    return num, den


@dataclass
class Bar:
    idx: int  # downbeat number in the file
    start: float  # s
    end: float  # s
    num: int
    den: int
    counts: Counter  # hits per role
    slots: dict  # role -> set of 16th positions played (0 .. n_slots - 1)
    n_slots: int  # 16th notes in the bar
    mean_layer: float  # mean velocity layer of the hits (0..3, as drum_kit)
    n_hits: int
    hit_lo: float  # the bar's hits are those with hit_lo <= t < hit_hi
    hit_hi: float


def layer(vel: int) -> int:
    """Velocity layer, as drum_kit: 0 (< 32), 1 (< 64), 2 (< 96), 3."""
    return 0 if vel < 32 else 1 if vel < 64 else 2 if vel < 96 else 3


def bars_of(song: Song) -> list[Bar]:
    """The song's bars, from pretty_midi's downbeats.

    - Bars shorter than 0.2 s (tempo / meter glitches) are skipped, so list positions can differ from Bar.idx. All
      per-bar labels are indexed by list position.
    - The last bar is as long as the bar before it (same meter), not cut at the end of the last note.
    - A hit belongs to the bar of its nearest 16th position, so a note played up to half a 16th early is beat 1 of
      the next bar.
    """
    db = [float(x) for x in song.downbeats]
    if not db:
        return []
    spans = []  # (downbeat number, start, end, num, den)
    for i, s in enumerate(db):
        num, den = meter_at(song, s)
        if i + 1 < len(db):
            e = db[i + 1]
        elif spans and spans[-1][0] == i - 1 and (spans[-1][3], spans[-1][4]) == (num, den):
            e = s + (spans[-1][2] - spans[-1][1])
        else:
            e = float(max(song.end, s + 1e-3))
        if e - s >= 0.2:
            spans.append((i, s, e, num, den))
    half = [(e - s) / max(1, round(num * 16 / den)) / 2 for _, s, e, num, den in spans]
    times = [h.t for h in song.hits]
    out = []
    for n, (i, s, e, num, den) in enumerate(spans):
        lo = s - half[n]
        if n + 1 == len(spans):
            hi = float("inf")
        elif abs(spans[n + 1][1] - e) < 1e-6:
            hi = spans[n + 1][1] - half[n + 1]
        else:  # a skipped bar follows
            hi = e - half[n]
        n_slots = max(1, round(num * 16 / den))
        slot_len = (e - s) / n_slots
        counts, slots, layers = Counter(), {}, []
        for h in song.hits[bisect.bisect_left(times, lo) : bisect.bisect_left(times, hi)]:
            counts[h.role] += 1
            slots.setdefault(h.role, set()).add(min(n_slots - 1, max(0, int(round((h.t - s) / slot_len)))))
            layers.append(layer(h.vel))
        out.append(
            Bar(
                i,
                s,
                e,
                num,
                den,
                counts,
                slots,
                n_slots,
                float(np.mean(layers)) if layers else 0.0,
                sum(c for r, c in counts.items() if r != "other"),
                lo,
                hi,
            )
        )
    return out


# ---- fills ----------------------------------------------------------------------------------------------------------
FILL_ROLES = ("kick", "snare", "tom")
PATTERN_ROLES = ("kick", "snare", "tom", "hh", "ohh", "ride", "crash")


def pattern_distance(a: Bar, b: Bar) -> float:
    """1 - Jaccard similarity of the (role, 16th position) pairs of two bars; 1 if their lengths differ."""
    if a.n_slots != b.n_slots:
        return 1.0
    pa = {(r, k) for r in PATTERN_ROLES for k in a.slots.get(r, set())}
    pb = {(r, k) for r in PATTERN_ROLES for k in b.slots.get(r, set())}
    if not pa and not pb:
        return 0.0
    return 1 - len(pa & pb) / len(pa | pb)


def _jacc(a: set, b: set) -> float:
    """Jaccard distance; 0 for two empty sets."""
    return 0.0 if not a and not b else 1 - len(a & b) / len(a | b)


def _beat_items(bar: Bar, k: int) -> set:
    """(role, 16th position inside the beat) of the kick / snare / tom hits on beat k (0-based) of the bar."""
    per = bar.n_slots / bar.num
    lo, hi = k * per, (k + 1) * per
    return {(r, s - lo) for r in FILL_ROLES for s in bar.slots.get(r, set()) if lo - 1e-9 <= s < hi - 1e-9}


def _medoid(bl: list[Bar]) -> Bar:
    return min(bl, key=lambda c: sum(pattern_distance(c, d) for d in bl))


def _spread(bl: list[Bar]) -> float:
    """Median distance from each bar to its most similar neighbour, so a 2-bar groove (A B A B) still counts."""
    if len(bl) < 2:
        return 0.0
    return float(np.median([min(pattern_distance(a, c) for c in bl if c is not a) for a in bl]))


def _end_of_bar_change(bars: list[Bar], i: int, radius: int = 4) -> dict:
    """Compare the end of bar i with the groove around it.

    The groove is the medoid of up to 4 earlier bars with >= 4 hits (the later bars when fewer than 2 precede).
    label: change (a run of changed beats that reaches the end of the bar and adds >= 2 kick / snare / tom hits),
    none, break (<= 40% of the groove's hits), no-groove (the bars around do not repeat each other) or unknown (too
    few bars around). For a change: start = the run's first beat (1-based), new = the run's new hits per role,
    cont = how many of the next 3 bars play the run's beats again.
    """
    b = bars[i]
    d = {"label": "none", "start": None, "new": Counter(), "cont": 0}
    prev = [bars[j] for j in range(max(0, i - radius), i) if bars[j].n_slots == b.n_slots and bars[j].n_hits >= 4]
    nxt = [
        bars[j]
        for j in range(i + 1, min(len(bars), i + radius + 1))
        if bars[j].n_slots == b.n_slots and bars[j].n_hits >= 4
    ]
    side = prev if len(prev) >= 2 else nxt if len(nxt) >= 2 else None
    if side is None:
        d["label"] = "unknown"
        return d
    if _spread(prev + nxt) > 0.5:
        d["label"] = "no-groove"
        return d
    ref = _medoid(side)
    if b.n_hits <= 0.4 * max(1, ref.n_hits):
        d["label"] = "break"
        return d
    start, new = b.num, Counter()
    for k in range(b.num - 1, -1, -1):
        mine, theirs = _beat_items(b, k), _beat_items(ref, k)
        if mine and _jacc(mine, theirs) >= 0.5:
            start = k
            for r, _ in mine - theirs:
                new[r] += 1
        else:
            break
    if start < b.num and sum(new.values()) >= 2:
        cont = 0
        for j in range(i + 1, min(len(bars), i + 4)):
            nb = bars[j]
            if nb.n_slots == b.n_slots and all(
                _jacc(_beat_items(b, k), _beat_items(nb, k)) < 0.5 for k in range(start, b.num)
            ):
                cont += 1
            else:
                break
        d.update(label="change", start=start + 1, new=new, cont=cont)
    return d


def _alternation_running(bars: list[Bar], i: int, theta: float = 0.25) -> bool:
    """An A B A B groove is already running: bar i nearly repeats bars i-2 and i-4 and differs from bar i-1."""
    b = bars[i]

    def dist(j):
        return pattern_distance(b, bars[j]) if 0 <= j < len(bars) and bars[j].n_slots == b.n_slots else None

    d1, d2, d4 = dist(i - 1), dist(i - 2), dist(i - 4)
    return d2 is not None and d4 is not None and d2 < theta and d4 < theta and (d1 is None or d1 >= theta)


def fill_analysis(bars: list[Bar], kick_share: float = 0.6) -> list[dict]:
    """Per bar: fill / fill-cont / none / break / no-groove / unknown.

    A bar whose end changes against the groove (_end_of_bar_change) is a fill, unless (first match wins):
      1. it is the first bar, or the bar before has < 4 hits: the drums come in;
      2. >= 60% of the change's new kick / snare / tom hits are kicks: a kick variation;
      3. an A B A B groove is already running;
      4. the changed beats last 3 bars counting this one, in the bars after it or right before it: a new groove.
    So a fill reaches the end of its bar: a small fill mid-bar with the groove back on the last beat is not one.
    A fill bar whose change covers the whole bar (from beat 1) right after a fill bar continues it: fill-cont.
    no-groove and unknown mean the rule cannot judge the bar.
    Keys: label, start (first beat of a fill), bars (length of a fill in bars), why (for none).
    """
    out = []
    for i in range(len(bars)):
        d = _end_of_bar_change(bars, i)
        res = {"label": d["label"], "start": None, "bars": None, "why": ""}
        if d["label"] == "change":
            tot = sum(d["new"].values())
            run, back = range(d["start"] - 1, bars[i].num), 0  # bars right before it that played the changed beats
            for j in (i - 1, i - 2):
                if (
                    j >= 0
                    and bars[j].n_slots == bars[i].n_slots
                    and all(_jacc(_beat_items(bars[i], k), _beat_items(bars[j], k)) < 0.5 for k in run)
                ):
                    back += 1
                else:
                    break
            if i == 0 or bars[i - 1].n_hits < 4:
                res.update(label="none", why="drums come in")
            elif d["new"]["kick"] >= kick_share * tot:
                res.update(label="none", why="kick variation")
            elif _alternation_running(bars, i):
                res.update(label="none", why="A B A B groove")
            elif back + d["cont"] >= 2:
                res.update(label="none", why="new groove")
            else:
                res.update(label="fill", start=d["start"], bars=1)
        out.append(res)
    head = None
    for i, res in enumerate(out):
        if res["label"] != "fill":
            head = None
        elif head is not None and res["start"] == 1:
            out[head]["bars"] += 1
            res.update(label="fill-cont", start=None, bars=None, why="continues the fill before")
        else:
            head = i
    return out


# ---- timekeeper and crashes -----------------------------------------------------------------------------------------
TK_VALUES = ("hihat", "open_hh", "ride", "crash", "tom", "none")  # also the tie-break order
CRASH_CUTS = (0.0, 0.25)  # accent crashes per bar -> 1 none / 2 up to one per 4 bars / 3 more


def felt_beats(num: int, den: int) -> float:
    """Beats per bar as a player counts them: dotted quarters in compound x/8 (6/8 -> 2, 12/8 -> 4), else quarter
    notes (2/2 -> 4, 3/4 -> 3)."""
    if den == 8 and num % 3 == 0:
        return num // 3
    return num * 4 / den


def timekeeper_of_bar(bar: Bar) -> str:
    """Who keeps time in a groove bar.

    - Crash (incl. china, splash) or tom, when it plays at least one 16th position per beat and at least as many
      positions as hi-hat + open hi-hat + ride together; the larger of the two wins.
    - Otherwise the repo rule: hi-hat / open hi-hat / ride with >= 0.5 hits per beat together, the most played.
    - Otherwise none. Beats are felt_beats.
    """

    def pos(*roles):
        return len(set().union(*(bar.slots.get(r, set()) for r in roles)))

    beats = felt_beats(bar.num, bar.den)
    hh, ohh, ride = (bar.counts[r] for r in ("hh", "ohh", "ride"))
    big, n = max((("crash", pos("crash")), ("tom", pos("tom"))), key=lambda x: x[1])
    if n >= beats and n >= pos("hh", "ohh", "ride"):
        return big
    if (hh + ohh + ride) / beats >= 0.5:
        return max((("hihat", hh), ("open_hh", ohh), ("ride", ride)), key=lambda x: x[1])[0]
    return "none"


def timekeepers(bars: list[Bar], fills: list[bool]) -> list[str | None]:
    """Per bar: timekeeper_of_bar, or None for bars with < 4 hits and fill bars (in a fill the toms are the fill)."""
    return [None if b.n_hits < 4 or f else timekeeper_of_bar(b) for b, f in zip(bars, fills)]


def crash_accents(bars: list[Bar], tk: list[str | None]) -> list[int]:
    """Per bar: accent crashes = crash / china / splash hits, except in bars where the crash keeps time."""
    return [0 if t == "crash" else b.counts["crash"] for b, t in zip(bars, tk)]


# ---- subdivision, feel, density -------------------------------------------------------------------------------------
TK_SOURCES = {
    "hihat": ("hh", "ohh", "ride"),
    "open_hh": ("hh", "ohh", "ride"),
    "ride": ("hh", "ohh", "ride"),
    "crash": ("crash",),
    "tom": ("tom",),
}
NO_SUBDIVISION_GROOVES = ("shuffle", "swing", "triplet")  # the groove tag already says it
DENSITY_CUTS = (3.5 / 16, 4.5 / 16, 6.5 / 16, 9.5 / 16)  # mean share of 16th positions -> level 1..5


def subdivisions(bars: list[Bar], tk: list[str | None], groove: str) -> list[str | None]:
    """Per bar: distinct 16th positions of the time-keeper per quarter note -> quarter (< 1.5) / 8th (< 3) / 16th.

    The time-keeper is the bar's timekeeper source (hi-hat + open hi-hat + ride together, or the crash, or the toms).
    None for fill bars, bars without a time-keeper and every bar of a shuffle / swing / triplet song.
    """
    out: list[str | None] = []
    for b, t in zip(bars, tk):
        if groove in NO_SUBDIVISION_GROOVES or t is None or t == "none":
            out.append(None)
            continue
        pos = set()
        for r in TK_SOURCES[t]:
            pos |= b.slots.get(r, set())
        rate = len(pos) / (b.n_slots / 4)
        out.append("quarter" if rate < 1.5 else "8th" if rate < 3 else "16th")
    return out


def feels(song: Song, bars: list[Bar], tk: list[str | None], accent: float = 0.8) -> list[str | None]:
    """Per bar: where the accented snare sits -> normal (beats 2 and 4) / half-time (beat 3), as the repo rule.

    Only 4/4 bars, and 2/2 read as 4/4. Accented snares only: snare and cross-stick hits at >= 80% of the bar's
    loudest, so ghost notes do not count. None for fill bars and bars that fit neither.
    """
    times = [h.t for h in song.hits]
    out: list[str | None] = []
    for b, t in zip(bars, tk):
        if t is None or (b.num, b.den) not in ((4, 4), (2, 2)):
            out.append(None)
            continue
        lo, hi = bisect.bisect_left(times, b.hit_lo), bisect.bisect_left(times, b.hit_hi)
        sn = [h for h in song.hits[lo:hi] if h.art in ("snare", "snare_xstick")]
        if not sn:
            out.append(None)
            continue
        top = max(h.vel for h in sn)
        q = (b.end - b.start) / 4
        pos = Counter(round((h.t - b.start) / q * 2) / 2 % 4 for h in sn if h.vel >= accent * top)
        n = sum(pos.values())
        b24, b3 = (pos[1.0] + pos[3.0]) / n, pos[2.0] / n
        out.append("half-time" if b3 >= 0.3 and b3 > b24 else "normal" if b24 >= 0.3 else None)
    return out


def densities(bars: list[Bar], tk: list[str | None]) -> list[float | None]:
    """Per bar: share of 16th positions where kick, snare (incl. ghost notes, cross-stick) or tom plays. Hi-hat, ride
    and crash do not count: how fast they play is subdivision. None for fill bars and bars with < 4 hits."""
    out: list[float | None] = []
    for b, t in zip(bars, tk):
        if t is None:
            out.append(None)
            continue
        occ = set()
        for r in ("kick", "snare", "tom"):
            occ |= b.slots.get(r, set())
        out.append(len(occ) / b.n_slots)
    return out


def density_level(dens: list[float | None], i0: int, i1: int) -> int | None:
    """Level 1-5 from the mean density of the window's groove bars. In a 4/4 bar of 16 positions: 1 = up to 3,
    2 = 4 (kick 1 + 3, snare 2 + 4), 3 = 5-6, 4 = 7-9, 5 = 10 or more (ghost-note funk, 16th double kick)."""
    xs = [x for x in dens[i0:i1] if x is not None]
    if not xs:
        return None
    return int(1 + sum(sum(xs) / len(xs) > c for c in DENSITY_CUTS))


def majority(vals: list, i0: int, i1: int, order: tuple = ()):
    """The most common non-None value of vals[i0:i1], or None. Ties go to the value earliest in order."""
    c = Counter(v for v in vals[i0:i1] if v is not None)
    if not c:
        return None
    top = max(c.values())
    tied = [v for v, n in c.items() if n == top]
    rank = {v: k for k, v in enumerate(order)}
    return min(tied, key=lambda v: (rank.get(v, len(rank)), str(v)))


# ---- groove ---------------------------------------------------------------------------------------------------------
GROOVES = ("straight", "shuffle", "swing", "triplet")  # triplet = compound feel: 6/8, 12/8, slow rock
ZONES = [
    ("on", 0.0, 0.04),
    ("sext", 0.137, 0.197),
    ("16th", 0.21, 0.29),
    ("trip1", 0.293, 0.373),
    ("8th", 0.46, 0.54),
    ("late", 0.58, 0.70),
    ("16th", 0.71, 0.79),
    ("sext", 0.803, 0.863),
    ("on", 0.96, 1.0),
]


def zone(x: float) -> str:
    """Where a note sits inside the beat (x = fraction of the beat)."""
    for name, lo, hi in ZONES:
        if lo <= x <= hi:
            return name
    return "other"


def onbeat_phase(song: Song, tol: float = 0.04, win: float = 0.2, min_off: float = 0.02) -> float:
    """Offset (in beats) between the file's beat grid and where the drums sit, from hits near the beat only (kick,
    snare, hi-hat, ride within +-0.2 beat), so swung off-beats cannot pull it. 0 unless it is at least 0.02 beat
    and 40% of the near-beat hits agree."""
    beats = song.beats
    ds = []
    for h in song.hits:
        if h.role not in ("hh", "ohh", "ride", "snare", "kick"):
            continue
        j = bisect.bisect_right(beats, h.t) - 1
        if 0 <= j < len(beats) - 1:
            x = (h.t - beats[j]) / (beats[j + 1] - beats[j])
            dd = x if x < 0.5 else x - 1.0
            if abs(dd) <= win:
                ds.append(dd)
    if len(ds) < 50:
        return 0.0
    ds = np.array(ds)
    hist, edges = np.histogram(ds, bins=np.arange(-win, win + 1e-9, 0.02))
    c = (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2
    near = ds[np.abs(ds - c) <= tol]
    off = float(np.median(near)) if len(near) else 0.0
    return off if abs(off) >= min_off and len(near) / len(ds) >= 0.4 else 0.0


def simple_bar_feel(c: Counter) -> str | None:
    """Zones of one bar's hi-hat / ride notes -> straight / triplet / shuffle / other (None = too few off-beats)."""
    straight = c["8th"] + c["16th"]
    if straight + c["trip1"] + c["late"] + c["sext"] < 2:
        return None
    if c["trip1"] >= 2 and c["late"] >= 2 and c["trip1"] + c["late"] >= 2 * straight:
        return "triplet"
    if c["late"] >= 2 and c["trip1"] <= 0.25 * c["late"] and c["late"] >= 2 * straight:
        return "shuffle"
    if c["trip1"] >= 2 and c["late"] == 0 and c["8th"] >= 2:  # swung 16ths (e late, & on time): straight
        return "straight"
    if straight >= 2 * (c["trip1"] + c["late"] + c["sext"]):
        return "straight"
    return "other"


def song_groove(song: Song, bars: list[Bar]) -> str:
    """The song's groove: straight / shuffle / swing / triplet, or unknown (the prompt then leaves it out).

    bars: the song's bars with >= 4 hits. Mostly compound x/8 (6/8, 9/8, 12/8) -> triplet. Otherwise every x/4 bar
    (x/2 read as x/4 with twice the beats) is classified from where its hi-hat / ride notes sit in the beat, and the
    song takes the groove of at least half of >= 8 classified bars. A shuffle played mostly on the ride, with the
    late notes on beats 2 and 4, is swing.
    """
    if not bars:
        return "unknown"
    if sum(b.den == 8 and b.num % 3 == 0 and b.num >= 6 for b in bars) >= 0.5 * len(bars):
        return "triplet"
    delta = onbeat_phase(song)
    times = [h.t for h in song.hits]
    votes, ride, hh, late_all, late_24 = Counter(), 0, 0, 0, 0
    for b in bars:
        if b.den == 4:
            nq, d = b.num, delta
        elif b.den == 2:
            nq, d = 2 * b.num, 2 * delta  # quarter beats; the offset was measured in half-note beats
        else:
            continue
        beat = (b.end - b.start) / nq
        tk = [
            h
            for h in song.hits[bisect.bisect_left(times, b.start - 1e-3) : bisect.bisect_left(times, b.end - 1e-3)]
            if h.role in ("hh", "ohh", "ride")
        ]
        zs = [(zone(((h.t - b.start) / beat - d) % 1.0), int(((h.t - b.start) / beat - d) % nq), h.role) for h in tk]
        f = simple_bar_feel(Counter(z for z, _, _ in zs))
        if f:
            votes[f] += 1
        if f == "shuffle":
            ride += sum(r == "ride" for _, _, r in zs)
            hh += sum(r in ("hh", "ohh") for _, _, r in zs)
            late_all += sum(z == "late" for z, _, _ in zs)
            late_24 += sum(z == "late" and k % 2 == 1 for z, k, _ in zs)
    n = sum(votes.values())
    if n < 8:
        return "unknown"
    top, v = votes.most_common(1)[0]
    g = top if v >= 0.5 * n else "mixed"
    if g == "shuffle" and ride > hh and late_24 >= 0.7 * max(1, late_all):
        g = "swing"
    return g if g in GROOVES else "unknown"


# ---- entry points ---------------------------------------------------------------------------------------------------
#: The prompt tags. The one definition: generate, evaluate, control_eval and render_demo import it.
CONTROL_KEYS = ("groove", "density", "intensity", "fills", "crashes", "timekeeper", "subdivision", "feel")
INTENSITY_CUTS = (1.76, 2.06, 2.34, 2.66)  # controls.py, unchanged: mean velocity layer (0..3) -> 1..5
SUB_ORDER = ("8th", "16th", "quarter")  # tie-break orders for the window's most common value
FEEL_ORDER = ("normal", "half-time")
UNJUDGED = ("no-groove", "unknown")  # bars the fill rule cannot judge
FILL_CUTS = (0.0, 0.15)  # controls.py, unchanged: share of bars with a fill -> 1..3


def song_labels(song: Song) -> dict:
    """All labels of a song, computed once over the whole song (fills look at the bars around, groove at the song).

    Keys: bars (list of Bar), groove, and per-bar lists that line up with bars (index them by list position, not
    Bar.idx): fill (bool), fill_label (see fill_analysis), timekeeper, crash_accents, subdivision, feel, density.
    """
    bars = bars_of(song)
    groove = song_groove(song, [b for b in bars if b.n_hits >= 4])
    fill_label = [r["label"] for r in fill_analysis(bars)]
    fill = [x in ("fill", "fill-cont") for x in fill_label]
    tk = timekeepers(bars, fill)
    return {
        "bars": bars,
        "groove": groove,
        "fill": fill,
        "fill_label": fill_label,
        "timekeeper": tk,
        "crash_accents": crash_accents(bars, tk),
        "subdivision": subdivisions(bars, tk, groove),
        "feel": feels(song, bars, tk),
        "density": densities(bars, tk),
    }


def bar_range(bars: list[Bar], t0: float, t1: float) -> tuple[int, int]:
    """(i0, i1): the bars whose midpoint lies inside [t0, t1) seconds, so a window that is off the bar lines by
    less than half a bar still gets the right bars."""
    mids = [(b.start + b.end) / 2 for b in bars]
    return bisect.bisect_left(mids, t0), bisect.bisect_left(mids, t1)


def bar_windows(bars: list[Bar], max_s: float = 20.0, hop_s: float = 10.0) -> list[tuple[int, int]]:
    """Windows of whole bars on the real bar lines, as (i0, i1): as many bars as fit in max_s; the next window starts
    on the bar nearest to hop_s later. Cut the tokens at bars[i0].start and bars[i1 - 1].end."""
    starts = [b.start for b in bars]
    out, i0 = [], 0
    while i0 < len(bars):
        i1 = i0 + 1
        while i1 < len(bars) and bars[i1].end - bars[i0].start <= max_s + 1e-6:
            i1 += 1
        out.append((i0, i1))
        if i1 >= len(bars):
            break
        target = starts[i0] + hop_s
        j = bisect.bisect_left(starts, target, lo=i0 + 1)
        i0 = min((x for x in (j - 1, j) if i0 < x < len(bars)), key=lambda x: abs(starts[x] - target))
    return out


def window_labels(sl: dict, i0: int, i1: int, *, t0: float | None = None, t1: float | None = None) -> dict:
    """Prompt tags of the window made of bars i0 .. i1-1 of sl["bars"]. None = leave the field out.

    - groove: the song's groove; None when unknown.
    - fills: 1-3, see fills_level.
    - density 1-5, intensity 1-5, crashes 1-3. timekeeper: hihat / open_hh / ride / crash / tom / none.
      subdivision: quarter / 8th / 16th, None when nothing keeps time. feel: normal / half-time.
    - t0, t1: the window in seconds, for fills_level (window_labels_at passes them).
    """
    bars = sl["bars"][i0:i1]
    n = sum(b.n_hits for b in bars)
    tk = majority(sl["timekeeper"], i0, i1, TK_VALUES)
    crash_rate = sum(sl["crash_accents"][i0:i1]) / len(bars) if bars else None
    return {
        "groove": None if sl["groove"] == "unknown" else sl["groove"],
        "fills": fills_level(sl, i0, i1, t0, t1),
        "density": density_level(sl["density"], i0, i1),
        "intensity": int(1 + sum(sum(b.mean_layer * b.n_hits for b in bars) / n > c for c in INTENSITY_CUTS))
        if n
        else None,
        "crashes": None if crash_rate is None else int(1 + sum(crash_rate > c for c in CRASH_CUTS)),
        "timekeeper": tk,
        "subdivision": majority(sl["subdivision"], i0, i1, SUB_ORDER) if tk not in (None, "none") else None,
        "feel": majority(sl["feel"], i0, i1, FEEL_ORDER),
    }


def fills_level(sl: dict, i0: int, i1: int, t0: float | None = None, t1: float | None = None) -> int | None:
    """The fills tag, as controls.py: the share of the window's bars with a fill -> 1 none / 2 up to 15% / 3 more.

    - Bars i0 .. i1-1; or, with t0 and t1 (a window in seconds), every bar that overlaps the window by more than half
      a 16th (controls.py also counts a cut bar as a bar). A fill then counts only if its bar's last beat is inside
      the window, because a fill sits at the end of its bar.
    - None when no fill was found and the fill rule could not judge more than half of the bars (drum solos,
      irregular parts, sparse drums).
    """
    if t0 is None or t1 is None:
        idx = list(range(i0, i1))
        counted = [sl["fill"][j] for j in idx]
    else:
        idx, counted = [], []
        for j, b in enumerate(sl["bars"]):
            tol = (b.end - b.start) / b.n_slots / 2
            if b.end > t0 + tol and b.start < t1 - tol:
                idx.append(j)
                last_beat = b.end - (b.end - b.start) / felt_beats(b.num, b.den)
                counted.append(bool(sl["fill"][j] and last_beat >= t0 - tol and b.end <= t1 + tol))
    if not idx:
        return None
    k = sum(counted)
    if not k and 2 * sum(sl["fill_label"][j] in UNJUDGED for j in idx) > len(idx):
        return None
    return int(1 + sum(k / len(idx) > c for c in FILL_CUTS))


def window_labels_at(sl: dict, t0: float, t1: float) -> dict:
    """window_labels for a window given in seconds, e.g. a repo segment (seg.start, seg.end). The other tags use the
    bars whose midpoint is inside [t0, t1) (bar_range); fills counts as fills_level says."""
    i0, i1 = bar_range(sl["bars"], t0, t1)
    return window_labels(sl, i0, i1, t0=t0, t1=t1)
