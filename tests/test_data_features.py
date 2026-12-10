"""Synthetic-wav tests for Agent 2 (data + features).

No real DAIC-WOZ data, no librosa, no pandas, no network required:
wavs are generated with the stdlib, split/transcript CSVs are tiny
fixtures in tmp_path. Run:  pytest tests/test_data_features.py -v
"""

import csv
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import (  # noqa: E402
    discover_daic_woz_root,
    find_participant_overlap,
    load_participants,
    load_splits,
    parse_transcript,
    participant_segments,
)
from src.features.audio_features import (  # noqa: E402
    FEATURE_NAMES,
    LIBROSA_AVAILABLE,
    extract_features,
    get_feature_names,
    make_synthetic_wav,
)


@pytest.fixture()
def bright_wav(tmp_path):
    return make_synthetic_wav(tmp_path / "bright.wav", frequency_hz=260.0,
                              duration_sec=2.0, amplitude=0.7)


@pytest.fixture()
def paused_low_wav(tmp_path):
    return make_synthetic_wav(tmp_path / "low.wav", frequency_hz=110.0,
                              duration_sec=3.0, amplitude=0.25,
                              tone_sec=0.5, pause_sec=0.6)


# --------------------------------------------------------------------------
# Feature shape / sanity
# --------------------------------------------------------------------------
def test_feature_dict_shape_and_no_nans(bright_wav):
    feats, names = extract_features(bright_wav)
    assert names == get_feature_names() == FEATURE_NAMES
    assert list(feats.keys()) == FEATURE_NAMES
    assert len(feats) == len(FEATURE_NAMES) > 80
    for key, value in feats.items():
        assert isinstance(value, float), key
        assert math.isfinite(value), f"non-finite {key}={value}"
    assert feats["duration_sec"] == pytest.approx(2.0, abs=0.05)
    assert feats["sample_rate"] == 16000
    assert feats["rms_mean"] > 0  # a real tone, not silence


def test_feature_names_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


def test_features_differ_by_pitch_and_pause(bright_wav, paused_low_wav):
    bright, _ = extract_features(bright_wav)
    low, _ = extract_features(paused_low_wav)
    # Pitch: bright tone's median F0 should be well above the low tone's.
    assert bright["f0_median"] > 1.5 * low["f0_median"]
    assert bright["f0_median"] == pytest.approx(260.0, rel=0.25)
    # Pauses: the chopped low tone has a much higher pause ratio.
    assert low["pause_ratio"] > 0.3
    assert bright["pause_ratio"] < low["pause_ratio"]
    assert low["n_pauses"] >= 2


def test_missing_wav_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        extract_features(tmp_path / "does_not_exist.wav")


def test_librosa_requirement_is_clear_when_absent(tmp_path):
    if LIBROSA_AVAILABLE:
        pytest.skip("librosa installed; the missing-librosa path is not exercised")
    wav = make_synthetic_wav(tmp_path / "probe.wav", duration_sec=0.5)
    with pytest.raises(ImportError, match="pip install librosa"):
        extract_features(wav, require_librosa=True)


# --------------------------------------------------------------------------
# Loader discovery
# --------------------------------------------------------------------------
def test_discovery_returns_none_cleanly_when_absent(tmp_path, monkeypatch):
    monkeypatch.delenv("DAIC_WOZ_PATH", raising=False)
    empty = tmp_path / "nothing_here"
    empty.mkdir()
    # Isolate cwd- and project-relative candidates (./data/raw etc.) from the
    # real repo copy that may now exist in the working tree.
    monkeypatch.chdir(empty)
    from src.data import loader as _loader_mod
    monkeypatch.setattr(_loader_mod, "_project_root", lambda: empty)
    assert discover_daic_woz_root(empty, search=False) is None
    assert discover_daic_woz_root(tmp_path / "missing_dir", search=False) is None


def _write_split(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Participant_ID", "PHQ_8Score", "PHQ_8Binary", "Gender", "PTSD"])
        w.writerows(rows)


def test_loader_parses_splits_and_no_participant_overlap(tmp_path):
    root = tmp_path / "DAIC-WOZ"
    root.mkdir()
    _write_split(root / "train_split.csv", [[300, 12, 1, "F", 40], [301, 3, 0, "M", 20]])
    _write_split(root / "dev_split.csv", [[302, 15, 1, "F", 55]])
    _write_split(root / "test_split.csv", [[303, 2, 0, "M", 10], [304, 20, 1, "F", 60]])

    splits = load_splits(root)
    assert [r["participant_id"] for r in splits["train"]] == [300, 301]
    assert splits["train"][0]["phq8_score"] == 12.0
    assert splits["train"][0]["phq8_binary"] == 1
    assert splits["dev"][0]["gender"] == "F"
    assert find_participant_overlap(splits) == set()

    # Leakage detector actually fires when an id appears in two splits.
    splits["dev"].append(dict(splits["train"][0]))
    assert find_participant_overlap(splits) == {300}


def test_load_participants_finds_wavs_and_transcripts(tmp_path):
    root = tmp_path / "DAIC-WOZ"
    root.mkdir()
    _write_split(root / "train_split.csv", [[300, 12, 1, "F", 40]])
    wav_dir = root / "300"  # nested layout variant must still be found
    wav_dir.mkdir()
    (wav_dir / "300_P.wav").write_bytes(b"")  # existence only; not read here
    (wav_dir / "300_D.wav").write_bytes(b"")
    (wav_dir / "300_TRANSCRIPT.csv").write_text(
        "speaker,start_time,end_time,text\nParticipant,0.0,1.0,hello\n", encoding="utf-8")

    people = load_participants(root)
    assert len(people) == 1
    person = people[0]
    assert person.participant_id == 300 and person.split == "train"
    assert set(person.wav_paths) == {"P", "D"}
    assert person.primary_wav.name == "300_P.wav"  # participant channel preferred
    assert person.transcript_path is not None and person.transcript_path.is_file()


# --------------------------------------------------------------------------
# Transcript parsing + participant-only masking
# --------------------------------------------------------------------------
@pytest.fixture()
def two_speaker_wav(tmp_path):
    # 0-1s: 220 Hz "participant", 1-2s: 440 Hz "Ellie" (must be masked out).
    wav = make_synthetic_wav(tmp_path / "two_speaker.wav",
                             segments=[(220.0, 1.0, 0.6), (440.0, 1.0, 0.6)])
    transcript = tmp_path / "900_TRANSCRIPT.csv"
    transcript.write_text(
        "speaker,start_time,end_time,text\n"
        "Participant,00:00:00.000,00:00:01.000,hello there friend\n"
        "Ellie,00:00:01.000,00:00:02.000,how are you feeling today\n",
        encoding="utf-8")
    return wav, transcript


def test_transcript_parsing_normalizes_speakers(two_speaker_wav):
    _wav, transcript = two_speaker_wav
    segments = parse_transcript(transcript)
    assert [s.speaker for s in segments] == ["participant", "ellie"]
    assert segments[0].start_sec == 0.0 and segments[0].end_sec == 1.0  # hh:mm:ss parsed
    assert [s.text for s in participant_segments(segments)] == ["hello there friend"]


def test_participant_only_masking_excludes_ellie(two_speaker_wav):
    wav, transcript = two_speaker_wav
    feats, _names = extract_features(wav, transcript)
    assert feats["transcript_available"] == 1.0
    assert feats["participant_only_applied"] == 1.0
    assert feats["segment_count"] == 1.0
    assert feats["words_total"] == 3.0  # participant words only, not Ellie's
    # F0 tracks the 220 Hz participant tone, not Ellie's 440 Hz.
    assert feats["f0_median"] == pytest.approx(220.0, rel=0.25)
    for value in feats.values():
        assert math.isfinite(value)


def test_binary_recomputed_from_score_and_unlabelled_test_split(tmp_path):
    # ID 409-style error: score 10 but CSV binary 0 -> recomputed y=1.
    root = tmp_path / "DAIC-WOZ"
    root.mkdir()
    _write_split(root / "train_split.csv", [[409, 10, 0, "M", 30], [410, 9, 1, "F", 12]])
    # Official test split: Participant_ID + gender ONLY, no labels.
    with (root / "test_split.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Participant_ID", "Gender"])
        w.writerow([411, "F"])
        w.writerow([412, "M"])

    splits = load_splits(root)
    assert splits["train"][0]["phq8_binary"] == 1  # recomputed from score >= 10
    assert splits["train"][0]["phq8_binary_in_csv"] == 0
    assert splits["train"][1]["phq8_binary"] == 0
    assert all(r["phq8_score"] is None and r["phq8_binary"] is None for r in splits["test"])
    people = load_participants(root, splits)  # must not crash on unlabelled test
    test_people = [p for p in people if p.split == "test"]
    assert [p.participant_id for p in test_people] == [411, 412]
    assert all(p.phq8_score is None and p.phq8_binary is None for p in test_people)


def test_bad_session_flags_and_excluded_sessions(tmp_path):
    root = tmp_path / "DAIC-WOZ"
    root.mkdir()
    _write_split(root / "train_split.csv",
                 [[318, 5, 0, "F", 10], [373, 14, 1, "M", 20], [342, 8, 0, "F", 10]])
    people = {p.participant_id: p for p in load_participants(root)}
    assert people[318].quality_flag == "sync_suspect"
    assert people[373].quality_flag == "interruption"
    assert 342 not in people  # officially excluded session skipped


def test_official_layout_audio_tab_transcript_and_covarep(tmp_path):
    root = tmp_path / "DAIC-WOZ"
    root.mkdir()
    _write_split(root / "train_split.csv", [[300, 12, 1, "F", 40]])
    (root / "300_AUDIO.wav").write_bytes(b"")  # existence only; not read here
    (root / "300_COVAREP.csv").write_text("F0,VUV\n100.0,1\n", encoding="utf-8")
    (root / "300_TRANSCRIPT.csv").write_text(
        "start\tstop\tspeaker\tvalue\n"
        "0.0\t1.5\tParticipant\thello there\n"
        "1.5\t2.5\tParticipant\tscrubbed_entry\n"
        "2.5\t3.5\tEllie\thow are you\n",
        encoding="utf-8")

    segments = parse_transcript(root / "300_TRANSCRIPT.csv")  # tab-separated, stop column
    assert [s.speaker for s in segments] == ["participant", "participant", "ellie"]
    assert segments[1].is_scrubbed is True
    kept = participant_segments(segments)  # scrubbed dropped by default
    assert [s.text for s in kept] == ["hello there"]

    people = load_participants(root)
    assert people[0].primary_wav.name == "300_AUDIO.wav"
    assert people[0].covarep_path is not None


def test_participant_segments_drop_short_turns_by_default():
    from src.data.loader import TranscriptSegment
    segs = [
        TranscriptSegment(speaker="participant", start_sec=0.0, end_sec=0.5, text="yes"),
        TranscriptSegment(speaker="participant", start_sec=1.0, end_sec=3.0, text="a longer answer"),
        TranscriptSegment(speaker="participant", start_sec=3.0, end_sec=4.0, text="xxx"),
        TranscriptSegment(speaker="ellie", start_sec=4.0, end_sec=6.0, text="next question"),
    ]
    assert [s.text for s in participant_segments(segs)] == ["a longer answer"]
    # Text branch may keep short turns explicitly.
    assert len(participant_segments(segs, min_duration_sec=0.0)) == 2


def test_extraction_without_transcript_flags_zero(bright_wav):
    feats, _ = extract_features(bright_wav)
    assert feats["transcript_available"] == 0.0
    assert feats["participant_only_applied"] == 0.0
    assert feats["words_per_sec"] == 0.0
