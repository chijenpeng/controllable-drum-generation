"""The 12-id AMT tag prefix: the structured JSON prompt in, 12 AMT ids out (and back).

The prefix sits before the mode flag:

    [start][tempo][time_signature][crashes][density][feel][fills][genre][groove][intensity][subdivision][timekeeper]
    [ANTICIPATE] music ...        (prefix at positions 0-11, the flag at 12, the music from 13)

The slot order is the key order of ``format_prompt``'s JSON. ``task`` and ``instruments`` have no slot: the
accompaniment tokens already carry the programs. Slot values come only from parsing the JSON that
``sample_prompt`` / ``format_prompt`` produced for the example; a missing key is that slot's NA. Nothing here draws
a dropout, so AMT sees exactly the fields MIDI-LLM sees.

Every id is a control-side drum slot in AMT space (``ANOTE_OFFSET + 128 * 128 + slot``). The sampler never samples
these, never puts a loss on them, and drops them when it decodes drums:

    drum slots 88..127 = AMT 54985..55024 (40 ids)
        54985                start
        54986..54993         NA of crashes, density, feel, fills, groove, intensity, subdivision, timekeeper
        54994..55024         the 31 tag values: tag by tag in that order, values in TAG_VALUES order
    drum slots 0..41 = AMT 54897..54938 (42 ids)
        54897 | 54898..54914 tempo NA | 17 bins of the JSON integer round(bpm)
        54915 | 54916..54921 time_signature NA | 6 meter classes
        54922 | 54923..54938 genre NA | the 16 KNOWN_GENRES of scripts/data/build_dataset.py, sorted
"""

from __future__ import annotations

import json

from drumgen.ar.vocab import ANOTE_OFFSET, DRUM_INSTR, MAX_PITCH
from drumgen.data.prompt import SYSTEM_PREFIX, TASK_GENERATE
from drumgen.data.tags import KNOWN_GENRES, TAG_VALUES, TAGS, check_tags, check_value  # noqa: F401

N_PREFIX = 12

#: Tempo bins of the JSON integer round(bpm).
TEMPO_BINS = ("<70",) + tuple(f"{b}-{b + 9}" for b in range(70, 200, 10)) + ("200-239", "240-279", ">=280")
#: Meter classes; any other time signature is "other".
METER_CLASSES = ("4/4", "2/4", "3/4", "1/4|1/8", "compound", "other")
_METER_OF = {
    "4/4": "4/4",
    "2/4": "2/4",
    "3/4": "3/4",
    "1/4": "1/4|1/8",
    "1/8": "1/4|1/8",
    "6/8": "compound",
    "12/8": "compound",
    "9/8": "compound",
    "6/4": "compound",
}

#: Prefix slots in order: start, then the JSON keys that have a slot.
SLOTS = (
    "start",
    "tempo",
    "time_signature",
    "crashes",
    "density",
    "feel",
    "fills",
    "genre",
    "groove",
    "intensity",
    "subdivision",
    "timekeeper",
)
#: Keys a prompt JSON may carry (task and instruments have no slot).
JSON_KEYS = frozenset({"task", "tempo", "time_signature", "instruments", "genre", *TAGS})

CTRL_DRUM = ANOTE_OFFSET + DRUM_INSTR * MAX_PITCH  # control-side drum slot 0
TAG_IDS = tuple(range(CTRL_DRUM + 88, CTRL_DRUM + 128))  # start, 8 NA, 31 values
INFO_IDS = tuple(range(CTRL_DRUM, CTRL_DRUM + 42))  # tempo NA + 17, meter NA + 6, genre NA + 16
PREFIX_IDS = INFO_IDS + TAG_IDS  # the 82 rows AMT-Tag adds to the trainable embedding rows
START_ID = TAG_IDS[0]


def _build_ids() -> dict[str, dict]:
    ids: dict[str, dict] = {}
    it = iter(TAG_IDS[1:])
    for k in TAGS:
        ids[k] = {None: next(it)}
    for k in TAGS:
        for v in TAG_VALUES[k]:
            ids[k][v] = next(it)
    if next(it, None) is not None:
        raise AssertionError("tag block not filled")
    it = iter(INFO_IDS)
    for slot, values in (("tempo", TEMPO_BINS), ("time_signature", METER_CLASSES), ("genre", KNOWN_GENRES)):
        ids[slot] = {None: next(it)}
        for v in values:
            ids[slot][v] = next(it)
    if next(it, None) is not None:
        raise AssertionError("song-info block not filled")
    return ids


#: slot -> {value: id}; the key None is the slot's NA.
SLOT_IDS = _build_ids()
#: id -> (slot, value); value None is NA.
ID_TO_SLOT = {i: (slot, v) for slot, m in SLOT_IDS.items() for v, i in m.items()}
ID_TO_SLOT[START_ID] = ("start", "start")
NA_IDS = {slot: m[None] for slot, m in SLOT_IDS.items()}

assert (CTRL_DRUM, START_ID, TAG_IDS[-1], INFO_IDS[-1]) == (54897, 54985, 55024, 54938)
assert len(TEMPO_BINS) == 17 and set(ID_TO_SLOT) == set(PREFIX_IDS) and len(PREFIX_IDS) == 82


def tempo_bin(bpm: int) -> str:
    """Bin of the JSON tempo, which is the integer round(bpm) that format_prompt wrote."""
    if type(bpm) is not int:
        raise TypeError(f"tempo must be the JSON integer, got {bpm!r}")
    if bpm < 70:
        return TEMPO_BINS[0]
    if bpm < 200:
        return TEMPO_BINS[1 + (bpm - 70) // 10]
    if bpm < 240:
        return "200-239"
    if bpm < 280:
        return "240-279"
    return ">=280"


def meter_class(time_signature: str) -> str:
    if not isinstance(time_signature, str):
        raise TypeError(f"time_signature must be a string, got {time_signature!r}")
    return _METER_OF.get(time_signature, "other")


def values_from_json(obj: dict) -> dict:
    """The 11 slot values after [start] read off a prompt JSON object; a missing key gives None (NA)."""
    extra = set(obj) - JSON_KEYS
    if extra:
        raise ValueError(f"prompt JSON has keys outside the contract: {sorted(extra)}")
    if obj.get("task") != TASK_GENERATE:
        raise ValueError(f"unexpected task {obj.get('task')!r}")
    out = {
        "tempo": tempo_bin(obj["tempo"]) if "tempo" in obj else None,
        "time_signature": meter_class(obj["time_signature"]) if "time_signature" in obj else None,
    }
    for k in (*TAGS, "genre"):
        if k in obj:
            check_value(k, obj[k])
        out[k] = obj.get(k)
    return {s: out[s] for s in SLOTS[1:]}


def parse_prompt(prompt: str) -> dict:
    """Slot values of a ``format_prompt`` string (SYSTEM_PREFIX + JSON + trailing space)."""
    if not (isinstance(prompt, str) and prompt.startswith(SYSTEM_PREFIX) and prompt.endswith(" ")):
        raise ValueError(f"not a format_prompt string: {str(prompt)[:80]!r}")
    return values_from_json(json.loads(prompt[len(SYSTEM_PREFIX) :]))


def _slot_id(slot: str, value) -> int:
    if value is not None and slot in TAG_VALUES:
        check_value(slot, value)
    try:
        return SLOT_IDS[slot][value]
    except KeyError:
        raise ValueError(f"{slot}={value!r} has no id") from None


def prefix_ids(values: dict) -> list[int]:
    """[start] + one id per slot; a slot missing from ``values`` or None is NA."""
    return [START_ID] + [_slot_id(s, values.get(s)) for s in SLOTS[1:]]


def prompt_to_ids(prompt: str) -> list[int]:
    return prefix_ids(parse_prompt(prompt))


def ids_to_values(ids) -> dict:
    """Inverse of ``prefix_ids``: 12 ids -> the 11 slot values (None = NA)."""
    ids = list(ids)
    if len(ids) != N_PREFIX or ids[0] != START_ID:
        raise ValueError(f"not a {N_PREFIX}-id prefix: {ids}")
    out = {}
    for slot, i in zip(SLOTS[1:], ids[1:]):
        got = ID_TO_SLOT.get(i)
        if got is None or got[0] != slot:
            raise ValueError(f"id {i} is not a {slot} id")
        out[slot] = got[1]
    return out


def describe() -> dict:
    """The id map as plain JSON data (saved next to an adapter, checked when one is loaded)."""
    return {
        "version": 1,
        "n_prefix": N_PREFIX,
        "slots": list(SLOTS),
        "start": START_ID,
        "ids": {slot: [[v, i] for v, i in m.items()] for slot, m in SLOT_IDS.items()},
    }
