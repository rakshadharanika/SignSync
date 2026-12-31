"""Pure NumPy hand-landmark normalization utilities.

This module implements the exact same math as `src/lib/landmarks.ts` in the
frontend so that live webcam landmarks and offline training landmarks share
identical feature scaling and ordering.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.config import (
    FEATURES_PER_FRAME,
    FEATURES_PER_HAND,
    NUM_COORDS,
    NUM_HANDS,
    NUM_LANDMARKS,
    SEQUENCE_LENGTH,
)


def normalize_single_hand(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Normalize 21 (x, y, z) landmarks for a single hand.

    Steps:
    1. Translate coordinates relative to the wrist (landmark index 0).
    2. Scale by the maximum Euclidean distance from the wrist across all 21
       landmarks so predictions are invariant to hand size and camera distance.
    3. Flatten into a 63-element float32 vector.
    """
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape[0] != NUM_LANDMARKS or arr.shape[1] < 2:
        raise ValueError(
            f"Expected {NUM_LANDMARKS} landmarks with at least 2 coords, got shape {arr.shape}"
        )

    # Pad z=0 if only (x, y) provided
    if arr.shape[1] == 2:
        zeros_z = np.zeros((NUM_LANDMARKS, 1), dtype=np.float32)
        arr = np.concatenate([arr, zeros_z], axis=1)
    else:
        arr = arr[:, :NUM_COORDS]

    wrist = arr[0:1, :]
    relative = arr - wrist
    distances = np.linalg.norm(relative, axis=1)
    scale = float(np.max(distances))
    if scale < 1e-6 or not np.isfinite(scale):
        scale = 1.0

    normalized = relative / scale
    return normalized.reshape(FEATURES_PER_HAND).astype(np.float32)


def pack_hands_feature_vector(
    hands: Sequence[Sequence[Sequence[float]]],
    handedness: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Pack up to 2 hands into a deterministic 126-float vector.

    Slot layout:
    - indices [0:63]   -> Left hand
    - indices [63:126] -> Right hand

    When handedness labels are unavailable, detected hands are sorted by wrist
    x-coordinate (ascending) and placed into slots 0 and 1.
    """
    vector = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)
    if not hands:
        return vector

    pairs: List[Tuple[str, Sequence[Sequence[float]]]] = []
    if handedness and len(handedness) == len(hands):
        for label, lm in zip(handedness, hands):
            pairs.append((str(label).strip().lower(), lm))
    else:
        # Deterministic fallback order by wrist x coordinate
        sorted_hands = sorted(hands, key=lambda h: float(h[0][0]) if h else 0.0)
        for idx, lm in enumerate(sorted_hands[:NUM_HANDS]):
            slot = "left" if idx == 0 else "right"
            pairs.append((slot, lm))

    left_filled = False
    right_filled = False
    for label, lm in pairs:
        if len(lm) != NUM_LANDMARKS:
            continue
        norm = normalize_single_hand(lm)
        if "left" in label and not left_filled:
            vector[:FEATURES_PER_HAND] = norm
            left_filled = True
        elif "right" in label and not right_filled:
            vector[FEATURES_PER_HAND:] = norm
            right_filled = True
        elif not left_filled:
            vector[:FEATURES_PER_HAND] = norm
            left_filled = True
        elif not right_filled:
            vector[FEATURES_PER_HAND:] = norm
            right_filled = True

    return vector


def pad_or_resample_sequence(
    frames: Sequence[np.ndarray],
    target_length: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Convert a variable-length list of 126-dim frames to shape (T, 126).

    - If there are more than `target_length` frames: uniformly sample indices.
    - If there are fewer than `target_length` frames: edge-pad by repeating the
      last valid frame so the motion ending is preserved without zero spikes.
    - If empty: return zeros of shape `(target_length, FEATURES_PER_FRAME)`.
    """
    if not frames:
        return np.zeros((target_length, FEATURES_PER_FRAME), dtype=np.float32)

    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != FEATURES_PER_FRAME:
        raise ValueError(
            f"Expected frames of shape (N, {FEATURES_PER_FRAME}), got {arr.shape}"
        )

    n = arr.shape[0]
    if n == target_length:
        return arr
    if n > target_length:
        indices = np.linspace(0, n - 1, num=target_length, dtype=int)
        return arr[indices]

    # n < target_length: repeat the last frame
    pad_count = target_length - n
    pad = np.repeat(arr[-1:, :], pad_count, axis=0)
    return np.concatenate([arr, pad], axis=0).astype(np.float32)


def static_vector_to_sequence(
    vector: np.ndarray,
    target_length: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Repeat a single 126-dim static landmark vector into a (T, 126) window.

    Used strictly when evaluating the 1D-CNN architecture on static image
    datasets so all three models are compared on the exact same eligible split.
    The evaluation report explicitly flags when sequence data is replicated
    from static frames vs. true dynamic video recordings.
    """
    vec = np.asarray(vector, dtype=np.float32).reshape(1, FEATURES_PER_FRAME)
    return np.repeat(vec, target_length, axis=0)


def parse_api_hand_payload(payload: Dict[str, Any]) -> np.ndarray:
    """Convert an API request dict containing `hands` / `landmarks` into (126,)."""
    hands = payload.get("hands")
    handedness = payload.get("handedness")
    if hands is not None:
        return pack_hands_feature_vector(hands, handedness)

    landmarks = payload.get("landmarks")
    if landmarks is not None:
        return pack_hands_feature_vector([landmarks], handedness)

    raise ValueError("Request must include either 'hands' or 'landmarks'.")
