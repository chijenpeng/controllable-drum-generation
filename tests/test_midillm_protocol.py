"""drumgen.midillm.eval_protocol: everything that needs no model; generate_drums is mocked."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drumgen.ar.sampling import stop_ticks
from drumgen.ar.vocab import DRUM_INSTR, DUR_OFFSET, TIME_OFFSET, make_note
from drumgen.data import drum_kit
from drumgen.data.dataset import write_segments
from drumgen.data.prompt import format_prompt
from drumgen.data.segment import Segment
from drumgen.midillm import eval_protocol as ev


def kit_drums(times: list[int]) -> list[int]:
    out: list[int] = []
    for i, t in enumerate(times):
        out += [TIME_OFFSET + t, DUR_OFFSET + 5, make_note(DRUM_INSTR, drum_kit.slot("kick" if i % 2 else "snare", 2))]
    return out


def make_segments(n: int = 4) -> list[Segment]:
    return [
        Segment(
            song_id=f"song{i}",
            split="validation",
            start=float(i),
            end=float(i) + 8.0,
            bpm=120.0,
            time_signature="4/4",
            drums=kit_drums([0, 50, 100, 150]),
            controls={33: [TIME_OFFSET, DUR_OFFSET + 3, make_note(33, 40)]},
            instr_classes={33: "Bass"},
            tags={"task": "generate drums", "density": 2, "feel": "normal", "timekeeper": "ride", "subdivision": "8th"},
        )
        for i in range(n)
    ]


@pytest.fixture
def segs_file(tmp_path: Path) -> Path:
    path = tmp_path / "validation.jsonl"
    write_segments(path, make_segments())
    return path


def make_table(tmp_path: Path, segs: list[Segment]) -> Path:
    table = tmp_path / "tag_control"
    table.mkdir()
    reqs = []
    for i in (1, 3):
        seg = segs[i]
        reqs.append(
            {
                "gen_id": f"w{i}_r0",
                "window": i,
                "index": i,
                "song_id": seg.song_id,
                "start": seg.start,
                "seed": 1000 * i,
                "set": {},
                "drop": [],
                "prompt": ev.build_prompt(seg),
                "serves": [],
            }
        )
        reqs.append(
            {
                "gen_id": f"w{i}_density_5",
                "window": i,
                "index": i,
                "song_id": seg.song_id,
                "start": seg.start,
                "seed": 1000 * i,
                "set": {"density": 5},
                "drop": [],
                "prompt": ev.build_prompt(seg, {"density": 5}),
                "serves": [["density", 5]],
            }
        )
    (table / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    return table


class FakeSampler:
    """generate_drums stand-in: records every call, returns a body with 3 fixed drum events."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(
        self, model, tokenizer, prompt, controls, end_ticks, cfg, *, return_body=False, backbone=None, info=None, **kw
    ):
        self.calls.append({"prompt": prompt, "controls": controls, "end_ticks": end_ticks, "cfg": cfg})
        drums = kit_drums([10, 60, 110])
        info["stop"] = "end"
        return drums, [1, *drums]


@pytest.fixture
def fake(monkeypatch) -> FakeSampler:
    sampler = FakeSampler()
    monkeypatch.setattr(ev, "generate_drums", sampler)
    monkeypatch.setattr(ev, "load_generator", lambda adapter, segments, dtype: (None, None, None))
    return sampler


def test_build_prompt_matches_generate_py_prompt_and_requests():
    seg = make_segments(1)[0]
    full = format_prompt(tempo=seg.bpm, time_signature="4/4", instruments=["Bass"], tags=seg.tags)
    assert ev.build_prompt(seg) == full
    assert ev.build_prompt(seg, task_only=True) == format_prompt(tags={"task": "generate drums"})
    d5 = json.loads(ev.build_prompt(seg, {"density": 5}).split("description: ")[1])
    assert d5["density"] == 5 and d5["timekeeper"] == "ride"
    no_sub = json.loads(ev.build_prompt(seg, {"timekeeper": "none"}, ["subdivision"]).split("description: ")[1])
    assert no_sub["timekeeper"] == "none" and "subdivision" not in no_sub


def test_sample_config_is_the_frozen_sampling():
    cfg = ev.sample_config(4000)
    assert (cfg.top_p, cfg.temperature, cfg.max_events, cfg.kit, cfg.allow_eos, cfg.seed, cfg.max_midi_tokens) == (
        0.98,
        1.0,
        600,
        True,
        False,
        4000,
        1012,
    )
    assert cfg.mode == "anticipate" and cfg.start_ticks == 0


def test_control_writes_resumable_gen_jsonl(tmp_path, segs_file, fake):
    segs = make_segments()
    table = make_table(tmp_path, segs)
    out = tmp_path / "run"
    args = ["control", "--segments", str(segs_file), "--adapter", "a", "--table", str(table), "--out", str(out)]
    ev.main([*args, "--limit", "3"])
    rows = [json.loads(x) for x in (out / "gen.jsonl").read_text().splitlines()]
    assert [r["gen_id"] for r in rows] == ["w1_r0", "w1_density_5", "w3_r0"]
    assert rows[0]["drums"] == kit_drums([10, 60, 110]) and rows[0]["stop_rule"] == "half16"
    # the request's prompt as is, its seed, the stop rule on the window
    c = fake.calls
    assert [x["prompt"] for x in c[:2]] == [ev.build_prompt(segs[1]), ev.build_prompt(segs[1], {"density": 5})]
    assert [x["cfg"].seed for x in c] == [1000, 1000, 3000]
    assert c[0]["end_ticks"] == stop_ticks(segs[1].end_ticks, segs[1].bpm) == 794
    assert c[0]["controls"] == segs[1].controls[33]
    # a crash leaves a partial last line: it is dropped, finished requests are not repeated
    with open(out / "gen.jsonl", "a") as f:
        f.write('{"gen_id": "w3_density_5", "dru')
    fake.calls.clear()
    ev.main(args)
    rows = [json.loads(x) for x in (out / "gen.jsonl").read_text().splitlines()]
    assert [r["gen_id"] for r in rows] == ["w1_r0", "w1_density_5", "w3_r0", "w3_density_5"]
    assert len(fake.calls) == 1
    ev.main(args)  # complete: nothing to do
    assert len(fake.calls) == 1


def test_control_rejects_a_misaligned_segments_file(tmp_path, segs_file, fake):
    table = make_table(tmp_path, make_segments())
    reqs = [json.loads(x) for x in (table / "requests.jsonl").read_text().splitlines()]
    reqs[0]["song_id"] = "other"
    (table / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    with pytest.raises(AssertionError, match="w1_r0"):
        ev.main(
            [
                "control",
                "--segments",
                str(segs_file),
                "--adapter",
                "a",
                "--table",
                str(table),
                "--out",
                str(tmp_path / "run"),
            ]
        )


def test_check_and_fakegen(tmp_path, segs_file, capsys):
    table = make_table(tmp_path, make_segments())
    ev.main(["check", "--segments", str(segs_file), "--table", str(table)])
    assert "0 prompt mismatches" in capsys.readouterr().out
    reqs = [json.loads(x) for x in (table / "requests.jsonl").read_text().splitlines()]
    reqs[1]["prompt"] += "x"
    (table / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    with pytest.raises(SystemExit):
        ev.main(["check", "--segments", str(segs_file), "--table", str(table)])
    ev.main(["fakegen", "--segments", str(segs_file), "--table", str(table), "--out", str(tmp_path / "fake")])
    rows = [json.loads(x) for x in (tmp_path / "fake" / "gen.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and rows[0]["drums"] == kit_drums([0, 50, 100, 150])


def windows_file(tmp_path: Path, segs: list[Segment], idx=(0, 2, 3)) -> Path:
    path = tmp_path / "windows.json"
    path.write_text(
        json.dumps(
            {
                "windows": [
                    {"index": i, "song_id": segs[i].song_id, "start": segs[i].start, "end": segs[i].end} for i in idx
                ]
            }
        )
    )
    return path


def test_quality_conditions_seeds_manifests_and_scoring(tmp_path, segs_file, fake):
    segs = make_segments()
    windows = windows_file(tmp_path, segs)
    out = tmp_path / "q"
    args = ["quality", "--segments", str(segs_file), "--adapter", "a", "--windows", str(windows), "--out", str(out)]
    ev.main([*args, "--generate-only", "--limit", "2"])
    assert len(fake.calls) == 4
    full = [json.loads(x) for x in (out / "full_tags" / "manifest.jsonl").read_text().splitlines()]
    none = [json.loads(x) for x in (out / "no_tags" / "manifest.jsonl").read_text().splitlines()]
    assert [r["index"] for r in full] == [0, 2] and [r["seed"] for r in full] == [0, 2000]
    assert "tags" not in full[0] and "tags" not in none[0]  # untagged manifest: evaluate.py reports no match_*
    assert full[0]["prompt"] == ev.build_prompt(segs[0]) and none[0]["prompt"] == format_prompt(
        tags={"task": "generate drums"}
    )
    assert full[0]["kit"] is True and full[0]["ref"] == segs[0].drums and full[0]["gen"] == kit_drums([10, 60, 110])
    tagged = [json.loads(x) for x in (out / "full_tags" / "manifest_tags.jsonl").read_text().splitlines()]
    assert tagged[0]["tags"] == segs[0].tags and not (out / "no_tags" / "manifest_tags.jsonl").exists()
    assert [x["cfg"].seed for x in fake.calls] == [0, 2000, 0, 2000]
    # resume: only the missing window is generated, and scoring runs (evaluate.py + paired full_tags - no_tags)
    fake.calls.clear()
    ev.main(args)
    assert len(fake.calls) == 2 and [x["cfg"].seed for x in fake.calls] == [3000, 3000]
    assert json.loads((out / "full_tags" / "metrics.json").read_text())["n"] == 3
    summary = json.loads((out / "summary.json").read_text())
    assert {"onset_f1_class", "groove_sim", "class_jsd", "layer_acc", "density_ratio"} <= set(summary["full_tags"])
    assert "full_tags - no_tags: 3 paired segments" in (out / "compare_full_vs_no_tags.txt").read_text()


def test_quality_rejects_wrong_window(tmp_path, segs_file, fake):
    segs = make_segments()
    path = windows_file(tmp_path, segs)
    spec = json.loads(path.read_text())
    spec["windows"][0]["start"] = 99.0
    path.write_text(json.dumps(spec))
    with pytest.raises(AssertionError):
        ev.main(
            [
                "quality",
                "--segments",
                str(segs_file),
                "--adapter",
                "a",
                "--windows",
                str(path),
                "--out",
                str(tmp_path / "q"),
            ]
        )
