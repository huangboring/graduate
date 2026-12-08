"""Enumerate source subsets and choose the highest predicted score."""
from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class SelectionConfig:
    radius: float = 5.0

    def __post_init__(self):
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError('Sector radius must be finite and positive metres')


def masks_for(count):
    """Stable binary order: empty first, full last. No source-ID features."""
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 8:
        raise ValueError('Exact subset enumeration supports 0 to 8 sources')
    return np.array([[(mask >> j) & 1 for j in range(count)]
                     for mask in range(1 << count)], dtype=bool).reshape(1 << count, count)


def choose_subset(logits, masks, candidates, rng=None, exploration=0.):
    if not 0 <= exploration <= 1:
        raise ValueError('Exploration probability must lie in [0,1]')
    if len(set(candidates)) != len(candidates) or tuple(masks.shape) != (len(logits), len(candidates)):
        raise ValueError('Subset masks must align with unique candidate IDs')
    if logits.ndim != 1 or not bool(torch.isfinite(logits).all()):
        raise ValueError('Subset logits must be a finite vector')
    if exploration and rng is None:
        raise ValueError('Training exploration requires an explicit seeded generator')
    # Sigmoid is monotone: raw-logit argmax avoids rounding/saturation ties.
    index = rng.randrange(len(logits)) if exploration and rng.random() < exploration else int(logits.argmax())
    mask = masks[index].detach().cpu().tolist() if torch.is_tensor(masks) else masks[index]
    return tuple(source for source, take in zip(candidates, mask) if take), index


def matched_random(candidates, learned, rng):
    chosen = set(rng.sample(tuple(candidates), len(learned['selected'])))
    return tuple(source for source in candidates if source in chosen)
