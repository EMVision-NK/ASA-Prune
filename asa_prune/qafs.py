from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ASA_PRUNE_ASSET_ROOT", PROJECT.parent))
DEFAULT_MODEL_PATH = ROOT / "MobileCLIP2-S0" / "mobileclip2_s0.pt"


def _normalize_frame_features(features: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(features):
        raise ValueError("Frame features must be real.")
    dtype = np.float32 if features.dtype == np.float32 else np.float64
    rows = np.ascontiguousarray(features, dtype=dtype)
    if rows.ndim != 2 or rows.shape[1] == 0 or not np.isfinite(rows).all():
        raise ValueError("Expected finite frame feature vectors.")
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    norms[norms < 10 * np.finfo(dtype).eps] = 1
    return rows / norms[:, None]


def _max_frame_cosines(rows, candidates, selected):
    remaining = rows[candidates]
    chosen = rows[selected]
    # Keep each dot product shaped (1, D) @ (D, K) to preserve rounding at ties.
    similarities = remaining[:, None, :] @ chosen.T
    return similarities[:, 0, :].max(axis=1)


@dataclass
class QAFSConfig:
    adaptive_keep_ratio: float = 0.2
    adaptive_min_frames: int = 24
    adaptive_max_frames: int = 40


class QAFS:
    def __init__(self, config: QAFSConfig | None = None) -> None:
        self.config = config or QAFSConfig()

    def select_frames(
        self, relevance_scores: np.ndarray, features: np.ndarray
    ) -> list[int]:
        count = len(relevance_scores)
        max_keep = min(count, max(0, int(self.config.adaptive_max_frames)))
        if max_keep == 0:
            return []
        min_keep = min(max_keep, max(0, int(self.config.adaptive_min_frames)))
        if min_keep == count:
            return list(range(count))

        scores = np.asarray(relevance_scores, dtype=float)
        first = int(np.argmax(scores))
        selected = [first]
        candidates = [idx for idx in range(count) if idx != first]
        threshold = self.config.adaptive_keep_ratio * scores.sum()
        cumulative = scores[first]
        rows = _normalize_frame_features(features)

        while len(selected) < max_keep:
            max_cosines = _max_frame_cosines(rows, candidates, selected)
            gains = scores[candidates] * (1.0 - max_cosines.astype(float, copy=False))
            next_idx = candidates.pop(int(np.argmax(gains)))
            selected.append(next_idx)
            cumulative += scores[next_idx]
            if len(selected) >= min_keep and cumulative >= threshold:
                break

        return sorted(selected)
