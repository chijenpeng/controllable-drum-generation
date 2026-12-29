from drumgen.ar.vocab import DRUM_INSTR
from drumgen.data.generic import (
    gm_family,
    hash_split,
    iter_midi_files,
    load_song_from_midi,
    slakh_split_from_name,
)


def test_gm_family_and_split_rules():
    assert gm_family(0) == "Piano" and gm_family(33) == "Bass" and gm_family(25) == "Guitar"
    assert gm_family(DRUM_INSTR) == "Drums" and gm_family(127) == "Sound Effects"
    assert slakh_split_from_name("Track00001") == "train"
    assert slakh_split_from_name("Track01501") == "validation"
    assert slakh_split_from_name("Track02098") == "test"
    assert {hash_split(f"song{i}") for i in range(500)} == {"train", "validation", "test"}


def test_load_song_from_midi(synthetic_slakh):
    files = iter_midi_files(synthetic_slakh)
    drums = next(f for f in files if f.name == "S00.mid")
    assert load_song_from_midi(drums, "train") is None  # drums only -> unusable
    # a merged file: concatenate the stems into one multitrack MIDI
    import mido

    track_dir = drums.parent.parent
    merged = mido.MidiFile(ticks_per_beat=480)
    for name in ("S00", "S01", "S02"):
        merged.tracks.extend(mido.MidiFile(track_dir / "MIDI" / f"{name}.mid").tracks)
    merged.save(track_dir / "merged.mid")
    song = load_song_from_midi(track_dir / "merged.mid", "train", drum_duration_ticks=1)
    assert song is not None and song.has_drums
    assert set(song.instr_classes.values()) == {"Bass", "Piano"}
    assert song.bpm == 120.0
