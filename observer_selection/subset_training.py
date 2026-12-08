"""Pairwise ranking supervision from frozen, past-context counterfactuals."""
import hashlib
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .preparation_cache import atomic_json, atomic_npz
from .reconstruction import PROTOCOL, ReconstructionHistory
from .rollout import Rollout
from .selection import masks_for
from .triangulation import triangulate_views


def ranking_loss(logits, errors_m, tau_m=.01):
    """Equations 15--17. tau is measured in metres, just like MPJPE labels."""
    if not math.isfinite(tau_m) or tau_m <= 0:
        raise ValueError('Ranking temperature tau_m must be positive finite metres')
    if logits.ndim != 1 or errors_m.shape != logits.shape:
        raise ValueError('Logits and measured errors must be aligned vectors')
    if not bool(torch.isfinite(logits).all() and torch.isfinite(errors_m).all()):
        raise ValueError('Ranking inputs must be finite')
    a, b = torch.triu_indices(len(logits), len(logits), offset=1, device=logits.device)
    if not len(a):
        return logits.sum()*0
    target = ((errors_m[b]-errors_m[a])/tau_m).sigmoid().detach()
    return F.binary_cross_entropy_with_logits(logits[a]-logits[b], target)


class SubsetTargetCache:
    """A label is reusable only for an identical acquired reconstruction context."""
    def __init__(self, directory, adapter_hash, replay_hash, batch_size=16):
        self.directory = directory/'ranking_targets_v1'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.contract = {'protocol': PROTOCOL, 'adapter_sha256': adapter_hash,
                         'replay_sha256': replay_hash, 'version': 1}
        self.batch_size = batch_size
        manifest = self.directory/'contract.json'
        if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != self.contract:
            raise ValueError('Ranking cache differs from frozen backend or replay')
        atomic_json(manifest, self.contract)
        self.geometry = {}
        self.hits = self.misses = 0

    @torch.no_grad()
    def measure(self, data, history, index, masks):
        frames, ids, _, _, _, _, truth, rotations = data
        if index not in self.geometry:
            points, states = [], []
            for mask in masks:
                views = (frames[index].observation, *(frames[index].packets[s]
                    for s, take in zip(frames[index].candidates, mask) if take))
                p, s = triangulate_views(views, truth[index, 15], rotations[index],
                                         [v.confidence for v in views])
                points.append(p); states.append(s)
            self.geometry[index] = np.stack(points), np.stack(states)
        points, states = self.geometry[index]
        inputs = history.inputs(index, points, states)
        digest = hashlib.sha256(json.dumps(self.contract, sort_keys=True).encode())
        for array in (*inputs, truth[index], np.array(history.floor), masks):
            array = np.ascontiguousarray(array)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())
        key = digest.hexdigest()
        path = self.directory/f'{key}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                errors = saved['errors_m'].copy()
                if str(saved['key'].item()) != key:
                    raise ValueError('Invalid ranking context cache')
            self.hits += 1
        else:
            prediction = history.predict_inputs(inputs)
            target = torch.as_tensor(truth[index], device=prediction.device)
            errors = torch.linalg.vector_norm(prediction-target, dim=-1).mean(-1).cpu().numpy()
            atomic_npz(path, key=np.array(key), errors_m=errors, raw_frame_id=np.array(ids[index]))
            self.misses += 1
        if errors.shape != (len(masks),) or not np.isfinite(errors).all():
            raise ValueError('Invalid measured subset errors')
        return errors


def fit_epoch(data, model, selector, config, cache, optimiser, epoch, *,
              tau_m=.01, label_stride=8, chunk_size=32, exploration=.2):
    frames, _, sizes, fixed, requester, _, truth, rotations = data
    rollout = Rollout(selector, frames, requester, truth[:, 15], rotations, sizes,
                      fixed, config, 2026+epoch)
    history = ReconstructionHistory(data, model, cache.batch_size)
    masks = masks_for(len(frames[0].candidates))
    losses, terms, regrets, accuracies = [], [], [], []
    hits_before, misses_before = cache.hits, cache.misses
    sampled = 0
    for index in range(1, len(frames)):
        step = rollout.step(frames[index], index, 'sample', exploration=exploration)
        # Current external packets are used here ONLY by the offline teacher, after choice.
        if (index-1) % label_stride == 0:
            errors = cache.measure(data, history, index, masks)
            logits = rollout.latest_subsets.logits
            measured = torch.as_tensor(errors, device=logits.device, dtype=logits.dtype)
            terms.append(ranking_loss(logits, measured, tau_m))
            predicted = int(logits.detach().argmax())
            regrets.append(float((errors[predicted]-errors.min())*1000))
            a, b = np.triu_indices(len(errors), 1)
            non_ties = np.abs(errors[a]-errors[b]) > 1e-8
            if non_ties.any():
                values = logits.detach().cpu().numpy()
                accuracies.append(float(((values[a]-values[b])*(errors[b]-errors[a]) > 0)[non_ties].mean()))
            sampled += 1
        history.append(index, step.points, step.states)
        if index % chunk_size == 0 or index == len(frames)-1:
            if terms:
                loss = torch.stack(terms).mean()  # mean pairs in frame, then mean sampled frames
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite pairwise ranking loss')
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(selector.parameters(), 1., error_if_nonfinite=True)
                optimiser.step()
                losses.append(float(loss.detach()))
                terms = []
            rollout.detach()  # retain values, truncate gradients across training segments
    return {'rank_loss': float(np.mean(losses)), 'optimizer_updates': len(losses),
            'ranking_frames': sampled, 'sampled_context_regret_mm': float(np.mean(regrets)),
            'pairwise_accuracy': float(np.mean(accuracies)) if accuracies else None,
            'exploration_probability': exploration, 'label_cache_hits': cache.hits-hits_before,
            'label_cache_misses': cache.misses-misses_before}
