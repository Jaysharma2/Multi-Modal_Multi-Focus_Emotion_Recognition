"""IEMOCAP label set and mapping.

Identical to the preprocessing in ``notebooks_original/1_DataProcessing.ipynb`` (cells 32-35 and 55):

* drop ``xxx`` (no annotator majority), ``dis``, ``oth``, ``fea``, ``sur`` (rare) and ``fru``;
* merge ``exc`` (excited) into ``hap`` (happy);
* drop utterances whose whole transcript is ``<s> ++GARBAGE++ </s>`` or ``<s> ++BREATHING++ </s>``.

Class indices follow the alphabetical order produced by ``sklearn.LabelEncoder`` in the notebooks.
"""

from __future__ import annotations

CLASSES: tuple[str, ...] = ("ang", "hap", "neu", "sad")
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
CLASS_NAMES: dict[str, str] = {"ang": "angry", "hap": "happy+excited", "neu": "neutral", "sad": "sad"}

DROPPED_LABELS: tuple[str, ...] = ("xxx", "dis", "oth", "fea", "sur", "fru")
MERGE_MAP: dict[str, str] = {"exc": "hap"}
NONVERBAL_ONLY_TRANSCRIPTS: tuple[str, ...] = ("<s> ++GARBAGE++ </s>", "<s> ++BREATHING++ </s>")

ALL_RAW_LABELS: frozenset[str] = frozenset(CLASSES) | frozenset(DROPPED_LABELS) | frozenset(MERGE_MAP)


def map_label(raw: str) -> str | None:
    """Map a raw IEMOCAP categorical label to one of ``CLASSES``; ``None`` means "drop this utterance".

    Unknown labels raise ``ValueError`` so that a changed label file cannot silently alter the class set.
    """
    label = raw.strip().lower()
    if label not in ALL_RAW_LABELS:
        raise ValueError(f"unknown IEMOCAP label {raw!r}")
    label = MERGE_MAP.get(label, label)
    return label if label in CLASS_TO_INDEX else None
