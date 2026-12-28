"""RAVDESS file discovery and filename parsing.

RAVDESS speech filenames encode every experimental factor, e.g.
``03-01-05-02-01-02-12.wav`` =
modality(03=audio-only) - vocal channel(01=speech) - emotion(05=angry) -
intensity(02=strong) - statement(01) - repetition(02) - actor(12).
Odd-numbered actors are male, even-numbered actors are female.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
# Fixed label order used everywhere (metrics, figures).
LABELS = [EMOTIONS[f"{i:02d}"] for i in range(1, 9)]

_PATTERN = re.compile(
    r"^(?P<modality>\d{2})-(?P<channel>\d{2})-(?P<emotion>\d{2})-"
    r"(?P<intensity>\d{2})-(?P<statement>\d{2})-(?P<repetition>\d{2})-"
    r"(?P<actor>\d{2})\.wav$"
)


@dataclass(frozen=True)
class Recording:
    path: Path
    emotion: str
    intensity: str  # "normal" | "strong" (neutral has normal only)
    statement: int
    repetition: int
    actor: int

    @property
    def sex(self) -> str:
        return "male" if self.actor % 2 == 1 else "female"


def parse_filename(path: Path) -> Recording:
    m = _PATTERN.match(path.name)
    if not m:
        raise ValueError(f"Unexpected RAVDESS filename: {path.name}")
    if m["channel"] != "01":
        raise ValueError(f"Expected speech channel (01), got: {path.name}")
    return Recording(
        path=path,
        emotion=EMOTIONS[m["emotion"]],
        intensity="strong" if m["intensity"] == "02" else "normal",
        statement=int(m["statement"]),
        repetition=int(m["repetition"]),
        actor=int(m["actor"]),
    )


def discover(data_dir: Path) -> list[Recording]:
    """Find all speech .wav files under ``data_dir`` (any nesting)."""
    recordings = [parse_filename(p) for p in sorted(data_dir.rglob("*.wav"))]
    if not recordings:
        raise FileNotFoundError(
            f"No .wav files under {data_dir}. Download Audio_Speech_Actors_01-24.zip "
            "from https://zenodo.org/record/1188976 and unzip it into data/ first."
        )
    return recordings
