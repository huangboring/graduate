"""Per frame: local features -> old source memory -> subsets -> acquire -> update."""
from collections import deque
from dataclasses import dataclass
import random

import numpy as np

from .features import frame_number
from .replay import ReplayProvider
from .selection import choose_subset, matched_random
from .state_bank import SourceStateBank
from .triangulation import _camera, camera_geometry, triangulate_views


@dataclass(frozen=True)
class StepResult:
    points: np.ndarray
    states: np.ndarray
    selected: tuple[str, ...]
    trace: dict


class Rollout:
    def __init__(self, selector, frames, requester, head, rotations, sizes, fixed, config, seed=2026):
        if not frames:
            raise ValueError('An initialization frame is required')
        self.selector, self.config = selector, config
        self.candidates = frames[0].candidates
        if requester in self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError('Local and external source IDs must be distinct')
        self.requester, self.head, self.rotations = requester, head, rotations
        self.sizes = sizes
        # fixed is used by raw-image rendering only; never changes selection geometry.
        self.rng = random.Random(seed)
        self.bank = SourceStateBank(frames[0].observation.target_id)
        self.local = deque([frames[0].observation], maxlen=selector.local_window+1)
        self._acquire_and_update(frames[0], self.candidates)
        self.latest_subsets = None

    def _acquire_and_update(self, frame, selected):
        if not selected:
            return ()
        obs = frame.observation
        packets = ReplayProvider(frame).acquire_many(selected, obs.target_id, obs.timestamp)
        self.bank.update_many(packets, selected, frame_number(obs), self.selector)
        return packets

    def step(self, frame, index, mode='learned', matched=None, exploration=0.):
        obs = frame.observation
        if frame.candidates != self.candidates or obs.target_id != self.bank.target_id:
            raise ValueError('Source roster and target must remain fixed within a replay')
        if frame_number(obs) != frame_number(self.local[-1])+1:
            raise ValueError('Local capture frame IDs must be consecutive')
        self.local.append(obs)
        now = frame_number(obs)
        ages = self.bank.ages(self.candidates, now)
        self.latest_subsets = None
        chosen_index = None
        if mode == 'all':
            selected = self.candidates
        elif mode == 'local':
            selected = ()
        elif mode == 'random':
            if matched is None:
                raise ValueError('Matched random requires reference decisions')
            selected = matched_random(self.candidates, matched, self.rng)
        elif mode in ('learned', 'sample'):
            local = self.selector.encode_local(self.local)
            records = [self.bank.records[s] for s in self.candidates]
            geometries = []
            for source in self.candidates:
                camera = self.bank.cameras[source]
                geometries.append(camera_geometry(_camera(obs),
                    (camera.camera_to_world, camera.intrinsics), self.sizes[self.requester],
                    self.sizes[source], self.config.radius))
            self.latest_subsets = self.selector.score_subsets(
                local, [v.memory for v in records], geometries, ages)
            selected, chosen_index = choose_subset(self.latest_subsets.logits, self.latest_subsets.masks,
                self.candidates, self.rng, exploration if mode == 'sample' else 0.)
        else:
            raise ValueError(f'Unknown acquisition policy: {mode}')
        # Complete choice is locked BEFORE any current external observation is accessed.
        packets = self._acquire_and_update(frame, selected)
        views = (obs, *packets)
        points, states = triangulate_views(views, self.head[index], self.rotations[index],
                                           [v.confidence for v in views])
        trace = {'source_frame_ages_before': dict(zip(self.candidates, ages)),
            'updated_sources': [p.observer_id for p in packets],
            'source_last_frames_after': {s: v.last_frame for s, v in self.bank.records.items()},
            'source_update_counts': dict(self.bank.update_counts)}
        if self.latest_subsets is not None:
            trace.update(subset_scores=self.latest_subsets.scores.detach().cpu().tolist(),
                         selected_subset_index=chosen_index)
        return StepResult(points, states, selected, trace)

    def detach(self):
        self.bank.detach()
