"""The base model, tokenizer and config load at a pinned Hub revision (from_pretrained is replaced: no network)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import drumgen.ar.train as T
from drumgen.amt import backbone as amt_backbone
from drumgen.ar.backbone import get_backbone
from drumgen.midillm.backbone import MIDI_LLM, MIDI_LLM_REVISION

MIDI_REPO = MIDI_LLM.default_model


@pytest.fixture
def seen(monkeypatch):
    """Revision passed to each from_pretrained call, by loader."""
    calls: dict[str, str | None] = {}

    class Model:
        def get_input_embeddings(self):
            return SimpleNamespace(weight=SimpleNamespace(shape=(MIDI_LLM.vocab_size,)))

        def to(self, device):
            return self

    def fake(kind, result):
        def from_pretrained(name, **kwargs):
            calls[kind] = kwargs["revision"]
            return result

        return SimpleNamespace(from_pretrained=from_pretrained)

    monkeypatch.setattr(T, "AutoTokenizer", fake("tokenizer", object()))
    monkeypatch.setattr(T, "AutoConfig", fake("config", SimpleNamespace()))
    monkeypatch.setattr(T, "AutoModelForCausalLM", fake("model", Model()))
    monkeypatch.setattr(T, "untie_output_embeddings", lambda model: None)
    return calls


def test_pins_match_the_recorded_inputs():
    recorded = json.loads(Path("configs/data/amt_baseline_inputs.json").read_text())["base_models"]
    assert recorded["midi_llm"]["revision"] == MIDI_LLM_REVISION == get_backbone("midi-llm").default_revision
    assert recorded["amt"]["revision"] == amt_backbone.AMT_REVISION
    assert get_backbone("amt").default_revision == get_backbone("amt-tag").default_revision == amt_backbone.AMT_REVISION


@pytest.mark.parametrize(
    "model_name, model_revision, expected",
    [(MIDI_REPO, None, MIDI_LLM_REVISION), (MIDI_REPO, "abc", "abc"), ("org/other", None, None)],
)
def test_revision_reaches_every_from_pretrained(seen, model_name, model_revision, expected):
    cfg = T.TrainConfig(model_name=model_name, model_revision=model_revision)
    T.load_tokenizer(cfg.model_name, cfg.model_revision)
    T.load_base_model(cfg, "cpu")
    assert seen == {"tokenizer": expected, "config": expected, "model": expected}


def test_load_adapter_loads_the_pinned_base(seen, monkeypatch):
    monkeypatch.setattr(T, "PeftModel", SimpleNamespace(from_pretrained=lambda base, path: SimpleNamespace(eval=list)))
    T.load_adapter("adapter", device="cpu")
    assert seen == {"config": MIDI_LLM_REVISION, "model": MIDI_LLM_REVISION}


def test_amt_repo_is_pinned_and_a_snapshot_path_is_not():
    assert T.base_revision(amt_backbone.AMT_REPO, "amt") == amt_backbone.AMT_REVISION
    assert T.base_revision("/some/snapshot/dir", "amt-tag") is None
