"""Geometric collision detection from recorded trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from iam.recording import Recording


def pair_overlaps(
    u: np.ndarray,
    v: np.ndarray,
    length: np.ndarray,
    width: np.ndarray,
    mask: np.ndarray,
) -> list[tuple[int, int]]:
    """Return index pairs (i, j) with i < j that have 2D box overlap.

    Longitudinal: intervals [u−length, u] overlap.
    Lateral: s_y = |Δv| − (w_i + w_j)/2 ≤ 0.
    """
    idx = np.where(mask)[0]
    n = len(idx)
    if n < 2:
        return []

    pairs: list[tuple[int, int]] = []
    for a in range(n):
        i = int(idx[a])
        for b in range(a + 1, n):
            j = int(idx[b])
            # AABB longitudinal: [u−L, u] intervals overlap
            rear_i = float(u[i] - length[i])
            rear_j = float(u[j] - length[j])
            front_i = float(u[i])
            front_j = float(u[j])
            if not (rear_i < front_j and rear_j < front_i):
                continue
            sy = abs(float(v[i] - v[j])) - 0.5 * (float(width[i]) + float(width[j]))
            if sy <= 0.0:
                pairs.append((i, j))
    return pairs


def overlapping_indices(
    u: np.ndarray,
    v: np.ndarray,
    length: np.ndarray,
    width: np.ndarray,
    mask: np.ndarray,
) -> set[int]:
    """Set of slot indices involved in at least one overlap this frame."""
    involved: set[int] = set()
    for i, j in pair_overlaps(u, v, length, width, mask):
        involved.add(i)
        involved.add(j)
    return involved


@dataclass(frozen=True)
class CollisionStats:
    """Aggregate collision metrics over a recording."""

    n_events: int
    n_frames_with_collision: int
    n_frames: int
    max_pairs_in_frame: int


def count_collision_events(rec: Recording) -> CollisionStats:
    """Count edge-triggered collision events keyed by stable vehicle ids.

    An event is counted when a vehicle-id pair transitions from not-overlapping
    to overlapping. Frames where the same pair remains overlapping do not add
    extra events.
    """
    prev_pairs: set[tuple[int, int]] = set()
    n_events = 0
    n_frames_with = 0
    max_pairs = 0

    for f in range(rec.n_frames):
        m = rec.mask[f]
        slot_pairs = pair_overlaps(
            rec.u[f], rec.v[f], rec.length[f], rec.width[f], m
        )
        id_pairs: set[tuple[int, int]] = set()
        for i, j in slot_pairs:
            id_i = int(rec.ids[f, i])
            id_j = int(rec.ids[f, j])
            if id_i < 0 or id_j < 0:
                continue
            pair = (id_i, id_j) if id_i < id_j else (id_j, id_i)
            id_pairs.add(pair)

        n_pairs = len(id_pairs)
        if n_pairs:
            n_frames_with += 1
            max_pairs = max(max_pairs, n_pairs)
        for pair in id_pairs:
            if pair not in prev_pairs:
                n_events += 1
        prev_pairs = id_pairs

    return CollisionStats(
        n_events=n_events,
        n_frames_with_collision=n_frames_with,
        n_frames=rec.n_frames,
        max_pairs_in_frame=max_pairs,
    )
