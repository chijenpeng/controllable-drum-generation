"""The 8 drum_labels tags, their values and the canonical genres, shared by all systems."""

from __future__ import annotations

#: The 8 drum_labels tags in JSON (sorted) order, with their values in order.
TAGS = ("crashes", "density", "feel", "fills", "groove", "intensity", "subdivision", "timekeeper")
TAG_VALUES: dict[str, tuple] = {
    "crashes": (1, 2, 3),
    "density": (1, 2, 3, 4, 5),
    "feel": ("normal", "half-time"),
    "fills": (1, 2, 3),
    "groove": ("straight", "shuffle", "swing", "triplet"),
    "intensity": (1, 2, 3, 4, 5),
    "subdivision": ("quarter", "8th", "16th"),
    "timekeeper": ("hihat", "open_hh", "ride", "crash", "tom", "none"),
}
#: Sorted copy of KNOWN_GENRES in drumgen/data/build.py (a test checks they are equal).
KNOWN_GENRES = (
    "blues",
    "classical",
    "country",
    "electronic",
    "folk",
    "funk",
    "hip hop",
    "jazz",
    "latin",
    "metal",
    "pop",
    "punk",
    "r&b",
    "reggae",
    "rock",
    "soul",
)


def check_value(key: str, value) -> None:
    """Raise unless ``value`` is a valid value of tags key ``key`` (8 tags + genre)."""
    if key == "genre":
        ok = isinstance(value, str) and value in KNOWN_GENRES
    elif key in TAG_VALUES:
        allowed = TAG_VALUES[key]
        ok = type(value) is type(allowed[0]) and value in allowed  # no bool, float or "1" for an int tag
    else:
        raise ValueError(f"{key!r} is not a tags key of the contract")
    if not ok:
        raise ValueError(f"{key}={value!r} is not a contract value")


def check_tags(tags: dict) -> None:
    """Raise unless a Segment's ``tags`` hold only the 8 tags + genre, with valid values."""
    for k, v in tags.items():
        check_value(k, v)
