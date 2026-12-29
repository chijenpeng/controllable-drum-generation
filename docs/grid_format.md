# Drum grid format (v0.1) — interface between the re-cut pipeline and the masked model

Version 0.1. The centred convention is the one the model trains on.
Producer: `scripts/data/recut_build.py` → `src/drumgen/data/{barlines,recut,grid}.py` (re-cut on true bar lines);
`scripts/data/recut_repack.py` (uncompressed shards + align filter); `scripts/data/recut_filter_ar.py` (same filter for the AR jsonl).
Consumer: `src/drumgen/diffusion/` (iterative masked generation model).

## Scope
- Only windows of exactly 4 consecutive **true** 4/4 bars (from the MIDI file's own tick grid,
  tempo map and time signatures, tick-0 anchored). No meter change inside the window.
  Tempo may change inside the window (step times follow the tempo map).
- 48 steps per bar → `T = 192` steps per window (12 steps per quarter note). `step_ticks = ticks_per_beat / 12`.
- A window is a window of the AR builder too (same list, same content filters: `max_events`, `min_drum_events`,
  `min_control_events`); `ar_line` in the sidecar is the line of the window in the AR jsonl of the build.

## Step convention (`shift`) — v0.1
Let `x = (tick - start_tick) / step_ticks` be the fractional step of a tick inside a window that starts on `start_tick`
(window start = grid point 0, grid point k = metrical position k of 192; a beat is 12 steps, a 16th is 3 steps,
an 8th-triplet is 4 steps). Two conventions are built (`shift` is stored in every sidecar row):

| | `shift = 0` (v0 text, dir `grid/`) | `shift = 0.5` (**centred**, dir `grid_centred/`, used by the model) |
|---|---|---|
| `step_s[k]` | time of `x = k` | time of `x = k - 0.5` |
| `step_s[0]` | window start | window start − ½ step |
| `step_s[192]` | window end | **window end − ½ step** (= time of `x = 191.5`) |
| step k covers | `x ∈ [k, k+1)` | `x ∈ [k-0.5, k+0.5)`, i.e. grid point k is the **centre** of step k |
| a hit exactly on the grid | step k, bin 0 | step k, **bin 4** |

Exact relation: `step_s[k] = tick2sec(start_tick + (k - shift) * step_ticks)` for k = 0..192, so for the centred grid
`step_s[192] = tick2sec(end_tick - 0.5 * step_ticks)`, and the window start is `step_s[0] + 0.5 * (step_s[1] - step_s[0])`
(equal up to a tempo change inside the first step). Step times are in tick space (musical time) mapped through the tempo
map, so a tempo change moves step times but never the step a note belongs to. The centred grid exists because on
`shift = 0` every metrical position sits on a step *boundary*: a hair-early note lands in `(k-1, bin 7)` and an exact one
in `(k, bin 0)`, and `step` is no longer the metrical position.

## Quantization (hit → step, bin)
```
u    = x + shift + 1e-6            # 1e-6 breaks float ties the same way for every hit
k    = floor(u)                    # step
bin  = clip(floor((u - k) * 8), 0, 7)
```
`bin` is the position inside step k in eighths of a step; for `shift = 0.5` bin 4 is the step centre, so a note on
the grid has `(k, 4)`. On the val sample of the real data (50 windows, 2,619 hits) 90.2 % of the hits are in bin 4.
A hit belongs to the window iff `0 <= k < 192`. For `shift = 0.5` that is `x ∈ [-0.5, 191.5)` (minus the epsilon):
the window is **half-open at the end**: a hit at exactly `x = 191.5` (the end of step 191) belongs to the next
window's step 0 (which starts at its own `x = -0.5`), so consecutive windows tile the song without double counting.
The grid window is therefore shifted by half a step against the AR window `[start_s, end_s)` (also half-open: an
onset exactly at `end_s` is not in it; `recut_build.py --closed-end` reproduces the old `ops.clip`, cross-check only). A hit up to ½ step *before* the window start is in the grid but not in
the AR window; one in `[191.5, 192)` is in the AR window but not in the grid. `n_drum_events_ar` / `n_hits_grid` in
the sidecar count both.

## One window = one record in a shard `*.npz` (arrays stacked over N windows) + a `*.jsonl` sidecar
| key | dtype | shape | meaning |
|---|---|---|---|
| `hit` | uint8 | [N, 192, 22] | 1 if the articulation has an onset quantized to this step |
| `vel` | uint8 | [N, 192, 22] | velocity layer 0..3 (`drum_kit.encode_hit`, layer velocities 24/48/80/112); 0 where `hit==0` |
| `off` | int8 | [N, 192, 22] | micro-timing bin 0..7 (above); 0 where `hit==0` (so 0 is also a valid bin: read it only where `hit==1`) |
| `acc` | uint8 | [N, 192, 56] | accompaniment features per step (below) |
| `step_s` | float32 | [N, 193] | absolute song time (s) of each step boundary, convention above; step k covers `[step_s[k], step_s[k+1])` |
| `beat_s` | float32 | [N, 4] | local quarter-note duration (s) at the start of each bar (tempo at bar start; not shifted) |

Articulation order = the 22-articulation drum vocabulary order (`drum_kit.ARTICULATIONS`).
Drum notes are mapped exactly as `drum_kit.compound_to_kit` does (channel 10 only; unmapped pitches are dropped).

**Collisions.** Two hits of the same articulation in the same step: the one with the larger raw MIDI velocity is kept
(the first wins a tie) together with its layer and bin; the other is lost and counted in `n_collisions`.

**`acc`** (56 = 16 + 16 + 12 + 12), all non-drum notes (channel ≠ 10; instrument = the channel's program at the note-on,
GM family = `program // 8`, pitch class = `pitch % 12`). A note's interval is `[on, off)` in steps, on the same
`shift`ed axis as the drum steps (`x + shift`); a note without note-off lasts 0.25 s, any note at most 9.99 s (AMT rules).
- [0:16] onset count per GM family: notes whose onset step is k (`floor(on_x + 1e-6) = k`), clipped to 3
- [16:32] sustain per GM family, 0/1: **note intersects the step interval** `[k, k+1)` (a note that started before the
  window and sounds into it counts; a note ending exactly on a step boundary does not occupy the next step; a note always
  occupies at least its onset step)
- [32:44] pitch-class onsets, 0/1 (onset step = k)
- [44:56] pitch-class active, 0/1 (same intersection rule as the sustain)

## Sidecar jsonl, one line per window, same order as the npz
`song_id`, `split`, `bar_index` (first bar, 0-based true bar), `start_s`, `end_s` (true window start / end, **not** `step_s`),
`bpm_local` (60 / `beat_s[0]`), `bpm_window` (AR segment bpm = 16 beats * 60 / window duration), `n_tempo_in_window`,
`start_tick`, `ticks_per_beat`, `shift`, `n_drum_events_ar`, `n_hits_grid`, `n_collisions`, `ar_line`, `genre`, `tags`.

- **`tags` = drum_labels fields only** (`drum_labels.CONTROL_KEYS`: groove, density, intensity, fills, crashes,
  timekeeper, subdivision, feel), recomputed on the window. **A missing key means NULL** (the label is undefined for
  this window); the loader maps a missing / `null` value to index 0. Nothing else is stored in `tags`.
- `genre` (source genre, may be null) is a separate sidecar field, not a tag, and is not a model input.

## Files
- The first v0 build wrote `grid[_centred]/<split>/shard_NNNNN.{npz,jsonl}` (compressed, 2000 windows, genre inside
  `tags`); the current `recut_build.py` writes `{split}_{idx:04d}.{npz,jsonl}` directly. `recut_repack.py` turns the old
  layout into uncompressed `{split}_{idx:04d}.npz` + `.jsonl` (memory-mappable by `diffusion/data.py`, genre moved out of
  `tags`), ~8000 windows per shard.
- **Align filter.** `songs_recut.jsonl` has an `align_score` per song = fraction of its drum onsets within 0.25 step of
  the 48-per-bar grid (`barlines.grid_alignment`, in tick space, from the bar line of the meter segment). Songs with
  `align_score < 0.6` (free-timing / mis-barred files) are dropped from training and evaluation of both models: windows of
  such songs are simply absent from the repacked shards (`recut_repack.py --songs-recut ... --min-align 0.6`) and from
  the AR files `train_align06.jsonl` / `validation_align06.jsonl` (`recut_filter_ar.py`, originals untouched). A song
  without a score would be kept. `ar_line` still refers to the unfiltered AR jsonl.
- The masked config carries `grid_shift` (0.5 for the centred shards); `eval.py` / `sample.py` read it
  from the checkpoint config.

## Export back to MIDI / AMT events
`time = step_s[k] + (off + 0.5) / 8 * (step_s[k+1] - step_s[k])` (= step centre + bin-centre residual; keeps its meaning
under tempo changes), then **minus the window start** to get times relative to the window:
`window_start = step_s[0] + shift * (step_s[1] - step_s[0])` (`diffusion/export.py: window_start`). Do not subtract
`step_s[0]` for the centred grid: that is half a step (~21 ms at 120 bpm) before the window start. A hit that would land
before the start (centred grid, ≤ ½ step early) is placed at time 0.
Velocity layer → the layer's representative velocity (`drum_kit.LAYER_VELOCITY`).
Because bin 4 spans `[4/8, 5/8)` of a step and the export takes the bin centre `4.5/8`, a note exactly on the grid is
exported `+1/16` step late (2.6 ms at 120 bpm, 2.59 ms median on 50 real val windows); accepted for v0.
