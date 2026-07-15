"""Robust VAD finite-state machine post-processor."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray


class VADState(str, Enum):
    SILENCE = "SILENCE"
    ONSET_BUFFER = "ONSET_BUFFER"
    SPEECH = "SPEECH"
    OFFSET_HANGOVER = "OFFSET_HANGOVER"


@dataclass
class FSMConfig:
    onset_threshold: float = 0.5
    offset_threshold: float = 0.35
    onset_frames: int = 3
    hangover_frames: int = 10
    min_speech_frames: int = 5


class RobustVADFSM:
    """Four-state speech/silence smoother over per-frame probabilities."""

    def __init__(self, cfg: FSMConfig | None = None):
        self.cfg = cfg or FSMConfig()
        self.reset()

    def reset(self) -> None:
        self.state = VADState.SILENCE
        self._onset_count = 0
        self._hangover_count = 0
        self._speech_run = 0

    def step(self, prob: float) -> Tuple[int, VADState]:
        cfg = self.cfg
        if self.state == VADState.SILENCE:
            if prob > cfg.onset_threshold:
                self.state = VADState.ONSET_BUFFER
                self._onset_count = 1
            return 0, self.state

        if self.state == VADState.ONSET_BUFFER:
            if prob > cfg.onset_threshold:
                self._onset_count += 1
                if self._onset_count >= cfg.onset_frames:
                    self.state = VADState.SPEECH
                    self._speech_run = self._onset_count
                    return 1, self.state
                return 0, self.state
            self.state = VADState.SILENCE
            self._onset_count = 0
            return 0, self.state

        if self.state == VADState.SPEECH:
            if prob < cfg.offset_threshold:
                self.state = VADState.OFFSET_HANGOVER
                self._hangover_count = 1
                return 1, self.state
            self._speech_run += 1
            return 1, self.state

        # OFFSET_HANGOVER
        if prob >= cfg.offset_threshold:
            self.state = VADState.SPEECH
            self._hangover_count = 0
            self._speech_run += 1
            return 1, self.state

        self._hangover_count += 1
        if self._hangover_count >= cfg.hangover_frames:
            # Drop ultra-short speech blips
            if self._speech_run < cfg.min_speech_frames:
                self.state = VADState.SILENCE
                self._speech_run = 0
                self._hangover_count = 0
                return 0, self.state
            self.state = VADState.SILENCE
            self._speech_run = 0
            self._hangover_count = 0
            return 0, self.state
        return 1, self.state

    def process(self, probs: Sequence[float]) -> Tuple[NDArray[np.int32], List[str]]:
        self.reset()
        labels: List[int] = []
        states: List[str] = []
        for p in probs:
            label, state = self.step(float(p))
            labels.append(label)
            states.append(state.value)
        return np.asarray(labels, dtype=np.int32), states


def labels_to_segments(
    labels: Sequence[int],
    hop_s: float = 0.01,
    min_duration_s: float = 0.05,
) -> List[dict]:
    """Convert frame labels to [{start, end, duration}] speech segments."""
    labels = list(labels)
    segments: List[dict] = []
    if not labels:
        return segments

    in_speech = False
    start_i = 0
    for i, lab in enumerate(labels):
        if lab == 1 and not in_speech:
            in_speech = True
            start_i = i
        elif lab == 0 and in_speech:
            in_speech = False
            start = start_i * hop_s
            end = i * hop_s
            if end - start >= min_duration_s:
                segments.append(
                    {
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "duration": round(end - start, 3),
                    }
                )
    if in_speech:
        start = start_i * hop_s
        end = len(labels) * hop_s
        if end - start >= min_duration_s:
            segments.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "duration": round(end - start, 3),
                }
            )
    return segments
