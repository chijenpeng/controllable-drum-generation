"""scripts/data/fetch_gigamidi.py --md5-list, on synthetic in-memory rows (no network, no ``datasets``)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import types

import mido
import pytest

from drumgen.paths import REPO_ROOT


def _load():
    spec = importlib.util.spec_from_file_location(
        "fetch_gigamidi", REPO_ROOT / "scripts" / "data" / "fetch_gigamidi.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(pitch: int) -> dict:
    """A one-note MIDI file: far below every quality filter of the default mode."""
    mid = mido.MidiFile()
    mid.tracks.append(mido.MidiTrack([mido.Message("note_on", note=pitch, velocity=90, time=0)]))
    buf = io.BytesIO()
    mid.save(file=buf)
    data = buf.getvalue()
    return {"md5": hashlib.md5(data).hexdigest(), "music": data, "genres_scraped": "rock", "title_scraped": f"t{pitch}"}


def _run(monkeypatch, rows: list[dict], *argv: str) -> tuple[int, dict]:
    calls = {}

    def load_dataset(name, **kwargs):
        calls.update(kwargs)
        return iter(rows)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    monkeypatch.setattr(sys, "argv", ["fetch_gigamidi.py", *argv])
    return _load().main(), calls


def test_md5_list_fetches_exactly_the_listed_songs(tmp_path, monkeypatch):
    rows = [_row(p) for p in range(40, 46)]
    wanted = [rows[4]["md5"], rows[1]["md5"]]
    listing = tmp_path / "ids.txt"
    listing.write_text("".join(f"{m}\n" for m in wanted))
    out = tmp_path / "out"
    status, calls = _run(
        monkeypatch, rows, "--out", str(out), "--split", "validation", "--md5-list", str(listing), "--revision", "abc"
    )
    assert status == 0 and calls["revision"] == "abc" and calls["split"] == "validation"
    assert sorted(p.stem for p in out.glob("*.mid")) == sorted(wanted)
    meta = [json.loads(line) for line in (out / "meta.jsonl").read_text().splitlines()]
    assert [(m["md5"], m["genre"], m["title"]) for m in meta] == [
        (rows[1]["md5"], "rock", "t41"),
        (rows[4]["md5"], "rock", "t44"),
    ]
    assert json.loads((out / "fetch_stats.json").read_text())["streamed"] == 5  # stops at the last listed song


def test_md5_list_reports_missing_songs(tmp_path, monkeypatch):
    rows = [_row(40)]
    listing = tmp_path / "ids.txt"
    listing.write_text(rows[0]["md5"] + "\n" + "0" * 32 + "\n")
    status, _ = _run(monkeypatch, rows, "--out", str(tmp_path / "out"), "--md5-list", str(listing))
    assert status == 1


def test_default_mode_still_filters(tmp_path, monkeypatch):
    status, calls = _run(monkeypatch, [_row(40)], "--out", str(tmp_path / "out"), "--n", "1")
    assert status == 0 and calls["revision"] is None and not list((tmp_path / "out").glob("*.mid"))
    with pytest.raises(SystemExit):
        _run(monkeypatch, [], "--out", str(tmp_path / "out"))


def test_shipped_lists():
    splits = REPO_ROOT / "configs" / "data" / "splits"
    fetch = _load()
    ids = {name: fetch.read_md5_list(splits / f"{name}.txt") for name in ("train20k", "val300", "test600")}
    assert {name: len(v) for name, v in ids.items()} == {"train20k": 22000, "val300": 300, "test600": 600}
    assert not ids["train20k"] & ids["val300"] and not ids["train20k"] & ids["test600"]
    assert not ids["val300"] & ids["test600"]
    strict = fetch.read_md5_list(splits / "test600_strict.txt")
    assert len(strict) == 304 and strict <= ids["test600"]
    for name in ids:
        lines = (splits / f"{name}.txt").read_text(encoding="ascii").splitlines()
        assert lines == sorted(set(lines))
