"""VSAS: local short-term context and subset-masked cross attention.

Projections and similarities are evaluated once per frame. Each subset has
its own masked softmax, value sum and shared scoring head.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn

from .features import compact_demand_features, compact_packet_features
from .selection import masks_for


@dataclass(frozen=True)
class LocalEncoding:
    current: torch.Tensor  # E_0,f
    context: torch.Tensor  # Q_0,f


@dataclass(frozen=True)
class SubsetScores:
    masks: torch.Tensor  # [2**N,N]; local always retained separately
    logits: torch.Tensor  # V_raw, [2**N]

    @property
    def scores(self):
        return self.logits.sigmoid()


class ViewSelector(nn.Module):
    architecture_version = 'vsas_frame_subset_v1'
    joints, hidden, local_window = 13, 64, 4
    demand_size, packet_size = 71, 41

    def __init__(self, scorer='vsas'):
        super().__init__()
        if scorer != 'vsas':
            raise ValueError('Use scorer=vsas; old per-source scorers are incompatible')
        self.scorer_kind = scorer
        self.local_encoder = self._encoder(71)
        self.local_gru = nn.GRU(64, 64, batch_first=True)
        self.source_encoder = self._encoder(41)
        self.source_gru = nn.GRUCell(64, 64)
        self.source_projection = nn.Linear(74, 64)
        self.query_projection = nn.Linear(64, 64)
        self.key_projection = nn.Linear(64, 64)
        self.value_projection = nn.Linear(64, 64)
        self.output_projection = nn.Linear(64, 64)
        self.attention_norm = nn.LayerNorm(64)
        self.ffn = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.ffn_norm = nn.LayerNorm(64)
        self.shared_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(),
                                         nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    @staticmethod
    def _encoder(size):
        return nn.Sequential(nn.Linear(size, 128), nn.LayerNorm(128), nn.GELU(),
                             nn.Linear(128, 64), nn.GELU())

    def tensor(self, value, size, name):
        p = next(self.parameters())
        result = torch.as_tensor(value, device=p.device, dtype=p.dtype)
        if result.shape != (size,) or not bool(torch.isfinite(result).all()):
            raise ValueError(f'{name} must be a finite [{size}] vector')
        return result

    def initial_state(self):
        return next(self.parameters()).new_zeros(64)

    def encode_local(self, observations):
        # Extra raw frame supplies the first window member's genuine predecessor.
        observations = list(observations)[-(self.local_window + 1):]
        if not observations:
            raise ValueError('At least one local observation is required')
        start = max(0, len(observations) - self.local_window)
        encoded = [self.local_encoder(self.tensor(compact_demand_features(
            observations[i], observations[i-1] if i else None, 13), 71, 'local features'))
            for i in range(start, len(observations))]
        temporal, _ = self.local_gru(torch.stack(encoded)[None])
        return LocalEncoding(encoded[-1], temporal[0, -1])

    def score_subsets(self, local, memories, geometries, frame_ages):
        if not isinstance(local, LocalEncoding):
            raise TypeError('Scoring requires current E and short-term Q')
        if not len(memories) == len(geometries) == len(frame_ages):
            raise ValueError('Source memory, geometry and frame ages must align')
        if any(not math.isfinite(float(x)) or x < 0 or int(x) != x for x in frame_ages):
            raise ValueError('Source frame ages must be nonnegative integers')
        e = self.tensor(local.current, 64, 'local E')
        context = self.tensor(local.context, 64, 'local Q')
        contents = [e]
        if memories:
            raw = torch.stack([torch.cat((self.tensor(q, 64, 'source Q'),
                self.tensor(g, 9, 'geometry G'), e.new_tensor([age])))
                for q, g, age in zip(memories, geometries, frame_ages)])
            contents.extend(self.source_projection(raw).unbind(0))
        tokens = torch.stack(contents)
        masks = torch.as_tensor(masks_for(len(memories)), device=e.device)
        q = self.query_projection(e).reshape(4, 16)
        k = self.key_projection(tokens).reshape(-1, 4, 16).transpose(0, 1)
        v = self.value_projection(tokens).reshape(-1, 4, 16).transpose(0, 1)
        similarities = torch.einsum('hd,hnd->hn', q, k) / 4.
        retained = torch.cat((torch.ones((len(masks), 1), device=e.device, dtype=torch.bool), masks), -1)
        weights = similarities[None].masked_fill(~retained[:, None], -torch.inf).softmax(-1)
        attended = torch.einsum('mhn,hnd->mhd', weights, v).reshape(len(masks), 64)
        h = self.attention_norm(e[None] + self.output_projection(attended))
        h = self.ffn_norm(h + self.ffn(h))
        logits = self.shared_head(torch.cat((h, context.expand(len(h), -1)), -1)).squeeze(-1)
        return SubsetScores(masks, logits)

    def update_source(self, packet, old_memory, last_frame=None):
        features = compact_packet_features(packet, last_frame, 13)
        encoded = self.source_encoder(self.tensor(features, 41, 'source features'))
        return self.source_gru(encoded, self.tensor(old_memory, 64, 'source Q'))

    def architecture_summary(self):
        return {'architecture_version': self.architecture_version, 'scorer': self.scorer_kind,
            'appearance': 'none', 'demand_features': 71, 'packet_features': 41,
            'hidden': 64, 'geometry_features': 9, 'source_projection': 'Linear74->64',
            'attention': 'local E query; local E and source Z keys/values; mask before softmax',
            'attention_heads': 4, 'head_dimension': 16, 'ffn_hidden': 128,
            'head': '[H64,Q_0,f64]->64->32->1; sigmoid for display, raw logits for loss/argmax',
            'local_window': 4, 'local_raw_buffer': 5, 'source_memory': 'persistent by source ID',
            'selector_parameters': sum(p.numel() for p in self.parameters()),
            'note': 'Subset-dependent normalization/value sums remain exponential in source count.'}
