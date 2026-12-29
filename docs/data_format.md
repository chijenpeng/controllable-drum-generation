# Data format

## From MIDI to events

Every stem of a song is tokenized with the Anticipatory Music Transformer (AMT)
tokenizer from the `anticipation` package. A note becomes a triplet

```
(TIME_OFFSET + onset_ticks, DUR_OFFSET + duration_ticks, NOTE_OFFSET + 128*instrument + pitch)
```

with 10 ms ticks, onsets < 100 s, durations < 10 s, instrument 0–127 = General
MIDI program, 128 = drums. Velocity is **not** represented.

Stems are assigned the instrument from Slakh's `metadata.yaml`
(`program_num`, or 128 when `is_drum`), merged and sorted by onset.

### Drum duration normalisation

Drum hits are transients: the note-off time of a kick carries no musical
information, but a generic tokenizer still spends a token on it and forces the
model to predict it. `scripts/data/build_dataset.py --drum-duration N` rewrites every
drum duration to `N` ticks (default `1`, i.e. 10 ms); `--drum-duration raw`
keeps the file values for an ablation. Open/closed hi-hat interaction is kept
as separate pitches (46 vs 42), which is how it is expressed in the data anyway.

### Canonical drum pitches

Drum note numbers differ between sources. Slakh/Lakh files are General MIDI
but split kicks over 35/36 and snares over 38/40; the Groove MIDI Dataset
(Roland TD-11) uses non-GM numbers for edge/rim articulations (22, 26, 58 —
about 10 % of its hits). `build_dataset.py --drum-map canonical` (default)
folds these onto one GM kit (`src/drumgen/data/drum_map.py`): 35→36,
40→38, 22→42, 26→46, 58→43, 55→49, 52→57, 59→51. GM articulations that are
musically distinct (side stick 37, pedal hi-hat 44, ride bell 53, tom rims)
and auxiliary percussion (tambourine, shakers, congas — about 22 % of Slakh
drum hits) are kept.

### Drum kit vocabulary with velocity layers (`--drum-map kit`, default)

`src/drumgen/data/drum_kit.py` re-encodes every drum hit as one of
22 articulations × 4 velocity layers = 88 drum ids (slot = articulation × 4 +
layer; layers are velocity 1–31 / 32–63 / 64–95 / 96–127):

kick · snare (a rimshot is simply its top velocity layer), snare cross-stick, snare rim-only click · hi-hat pedal, closed bow, closed
edge, open bow, open edge · ride bow, bell, edge · crash 1 bow/edge, crash 2
bow/edge · china · splash · tom 1, tom 2 (rack), tom 3, tom 4 (floor).

General MIDI sources map 40 (Electric Snare) → snare, 42 → closed edge, 46 → open bow, 49/57 → crash 1/2
edge, 50/48 → tom 1, 47/45 → tom 2, 43 → tom 3, 41 → tom 4; the Groove MIDI Dataset's
TD-11 numbers (22, 26, 55, 52, 59, 58, rims) map to the corresponding bow /
edge articulations (`--kit-source gmd`); its snare rim (40) is a rimshot in
practice (median velocity 127, 40 % on the backbeat) and maps to `snare`. Pitches that are not part of a drum
kit (tambourine, shakers, congas, claps, cowbell, …) are **dropped**: in Slakh
they are 22 % of drum hits but 94 % of the time they double an existing
hi-hat / ride, and only 2 % of windows use them as the sole timekeeper.

Velocity is read *before* the AMT tokenizer discards it. The 88 ids overlap
the GM pitch range, so the model's embedding / lm_head rows for them are
re-initialised from the articulation's GM pitch row (`train.py
init_kit_embeddings`) and trained (PEFT `trainable_token_indices`) together
with a LoRA on `lm_head`. `--kit-no-velocity` puts every hit on layer 2 for
the velocity-free ablation with the same articulation vocabulary. Rendering
decodes each id back to its GM pitch with velocity 24 / 48 / 80 / 112.

### Velocity (plain GM data)

AMT tokens carry no velocity, so rendered MIDI uses fixed values: 120 for
drums and 90 for the other instruments (`midi_io.events_to_midi`,
`generate.py --velocity`).

## Segments

`segment_events` slides a window (default 20 s, hop 10 s) over the merged
stream and keeps windows with at least 8 drum and 8 non-drum notes. A window
with more than `max_events` notes (default 600, i.e. 1,800 tokens) is cut at
the onset of its 600th note so the whole example fits the 2,048-token context
of MIDI-LLM together with the prompt. Each segment stores

```
drums:    AMT events of the drum part, times relative to the window start
controls: {instrument: AMT events} of every other instrument
bpm, time_signature, instr_classes (program -> Slakh instrument class)
```

in `data/processed/<name>/{train,validation,test}.jsonl`.

## Training sequence

```
<|begin_of_text|> You are a world-class drummer. Write a drum track ... description:
{"task": "generate drums", "tempo": 101, "time_signature": "4/4", "instruments": ["Bass", "Guitar", "Piano"]}
<ANTICIPATE>  (control | drum | rest triplet)*  <|end_of_text|>
```

* The prompt is tokenized with the Llama tokenizer. Optional attributes are
  dropped at random (`attr_drop_prob`), and with `task_only_prob` only the task
  is kept (for classifier-free guidance at inference).
* With `instr_drop_prob` the example conditions on a random non-empty subset of
  the non-drum instruments, so the model works with partial arrangements.
* Controls are the non-drum events shifted by `CONTROL_OFFSET`, interleaved
  so that each control is emitted 5 s (`DELTA`) before its onset. The drum
  part is padded with one `REST` event per silent second so all controls are
  consumed before the sequence ends.
* Labels are `-100` on the prompt, the `ANTICIPATE` flag and every control
  token. The loss is computed on drum triplets, rests and the final eos.
* All AMT ids are shifted by `128256` (`LLAMA_VOCAB_SIZE`) to land in
  MIDI-LLM's extended vocabulary.

`mode: concat` writes controls as plain events followed by a `SEPARATOR`
triplet and then the drums; it is an ablation of the anticipation format.

## Control tags

With `build_dataset.py --controls --align-bars --source midi-dir` every window carries the tags of
`data/drum_labels.py`, computed on the song's real bars and cut into windows: `groove`, `fills`, `density`,
`intensity`, `crashes`, `timekeeper`, `subdivision` and `feel`. A tag with no value (None) is left out. The rules
are in [`drum_labels.md`](drum_labels.md). They are rendered into the JSON prompt like any other field and dropped
independently during training, so any subset can be given at inference. Generated drums are scored with the same
rules (`data/label_eval.py`, used by `scripts/eval/evaluate.py` and `scripts/eval/control_eval.py`).
(`--source slakh-stems --controls` still uses the old rules of `data/controls.py`.)
