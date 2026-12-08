"""Causal feature preparation, separate from learnable encoders.

Availability masks say a number exists, NOT that a joint is visible or correct.
The encoder never reads backend_context, packet payloads, or pose ground truth.
"""
from __future__ import annotations

import math
import numpy as np

from .types import Observation, Packet


def frame_number(view):
    value = view.frame_id
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('An explicit positive integer capture frame_id is required')
    return int(value)


def _mask(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must contain only boolean/0/1 availability values")
    return array.astype(bool)


def _box(value: np.ndarray) -> tuple[np.ndarray, float]:
    box = np.asarray(value, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("bbox must be finite [x0,y0,x1,y1]")
    dimensions = box[2:] - box[:2]
    if np.any(dimensions <= 0):
        raise ValueError("bbox must have positive width and height")
    return (box[:2] + box[2:]) / 2, float(dimensions.max())


def _observed_features(observation: Observation | Packet, joints: int | None):
    xy = np.asarray(observation.xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] == 0:
        raise ValueError("xy must have shape [J,2] with J > 0")
    if joints is not None and xy.shape[0] != joints:
        raise ValueError(f"expected {joints} joints, got {xy.shape[0]}")
    valid = _mask(observation.valid, (len(xy),), "valid")
    if not np.isfinite(xy[valid]).all():
        raise ValueError("available xy coordinates must be finite")
    center, scale = _box(observation.bbox)
    normalized = np.where(valid[:, None], (xy - center) / scale, 0.0)
    confidence = np.zeros(len(xy), dtype=np.float64)
    confidence_valid = np.zeros(len(xy), dtype=bool)
    if observation.confidence is not None:
        provided = np.asarray(observation.confidence, dtype=np.float64)
        if provided.shape != (len(xy),):
            raise ValueError("confidence must have shape [J]")
        confidence_valid = valid & np.isfinite(provided)
        if np.any((provided[confidence_valid] < 0) | (provided[confidence_valid] > 1)):
            raise ValueError("confidence must be normalized to [0,1] before encoding")
        confidence = np.where(confidence_valid, provided, 0.0)
    return normalized, valid, confidence, confidence_valid, center, scale






def _compact_observed(observation, joints):
    """Compact encoding assumes whole-view availability and finite confidences.

    Official prepared replays repeat bbox_valid for every joint. Reject mixed
    per-joint masks rather than silently discarding their missingness semantics.
    """
    values = _observed_features(observation,joints)
    _, valid, _, confidence_valid, _, _ = values
    if not np.all(valid == valid[0]):
        raise ValueError('Compact encoding requires whole-view availability; use legacy for per-joint masks')
    if valid[0] and not confidence_valid.all():
        raise ValueError('Compact encoding requires finite confidences for available joints')
    return values


def compact_demand_features(observation, previous=None, joints=None):
    """5J+6: xy/confidence/frame difference; box values, frame gap, two masks.

    Box centre is divided by its long side and the long side uses log1p pixels.
    Frame differences and frame gaps are NOT converted to seconds or logarithms.
    """
    now = frame_number(observation)
    xy, valid, confidence, _, center, scale = _compact_observed(observation, joints)
    delta = np.zeros_like(xy)
    gap, available = 0, False
    if previous is not None:
        if previous.target_id != observation.target_id:
            raise ValueError('Previous observation belongs to a different target')
        gap = now - frame_number(previous)
        if gap <= 0:
            raise ValueError('Previous frame must strictly precede current frame')
        old, old_valid, *_ = _compact_observed(previous, len(xy))
        available = bool(valid[0] and old_valid[0] and gap == 1)
        if available:
            delta = xy - old
    rows = np.column_stack((xy, confidence, delta))
    globals_ = [*(center / scale), math.log1p(scale), gap, float(valid[0]), float(available)]
    result = np.concatenate((rows.reshape(-1), globals_)).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Local features exceed finite float32 range')
    return result


def compact_packet_features(packet, last_frame=None, joints=None):
    """3J+2: xy/confidence, target-observation availability, acquisition frame gap."""
    now = frame_number(packet)
    xy, valid, confidence, *_ = _compact_observed(packet, joints)
    gap = 0 if last_frame is None else now - last_frame
    if last_frame is not None and (not isinstance(last_frame, (int, np.integer)) or gap <= 0):
        raise ValueError('New packet frame must be newer than the stored frame')
    result = np.concatenate((np.column_stack((xy, confidence)).reshape(-1),
                             [float(valid[0]), gap])).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Source features exceed finite float32 range')
    return result
