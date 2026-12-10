"""Data domain (Agent 2): DAIC-WOZ discovery/parsing. See loader.py docstring."""
from .loader import (  # noqa: F401
    BAD_SESSION_FLAGS,
    EXCLUDED_PARTICIPANT_IDS,
    ParticipantRecord,
    TranscriptSegment,
    candidate_roots,
    discover_daic_woz_root,
    find_participant_overlap,
    index_covarep,
    load_participants,
    load_splits,
    parse_transcript,
    participant_segments,
    split_count_warnings,
)
