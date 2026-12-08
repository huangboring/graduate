"""Per-source observation memory D; camera metadata is stored separately."""
from dataclasses import dataclass, replace

import numpy as np
import torch

from .calibration import rigid
from .features import frame_number


@dataclass(frozen=True)
class SourceState:
    memory: torch.Tensor  # Q_j,f, before acquisition at f
    last_frame: int


@dataclass(frozen=True)
class CameraState:
    camera_to_world: np.ndarray
    intrinsics: np.ndarray
    frame_id: int


class SourceStateBank:
    def __init__(self, target_id):
        self.target_id = target_id
        self.records: dict[str, SourceState] = {}
        self.cameras: dict[str, CameraState] = {}
        self.update_counts: dict[str, int] = {}

    def update_many(self, packets, selected, current_frame, selector):
        """Validate/compute a whole response before committing any memory or camera."""
        packets, selected = tuple(packets), tuple(selected)
        names = tuple(p.observer_id for p in packets)
        if len(set(selected)) != len(selected) or len(set(names)) != len(names) or set(names) != set(selected):
            raise ValueError('Response must contain exactly one packet per selected source')
        updates, cameras = {}, {}
        for packet in packets:
            old = self.records.get(packet.observer_id)
            f = frame_number(packet)
            if packet.target_id != self.target_id:
                raise ValueError('Source packet belongs to a different target')
            if f != current_frame:
                raise ValueError('Replay acquisition must match the requested capture frame')
            if old is not None and f <= old.last_frame:
                raise ValueError('New source frame must be newer than stored frame')
            camera = rigid(packet.payload['camera_to_world'], 'source camera').copy()
            k = np.asarray(packet.payload['intrinsics'], dtype='f8').copy()
            if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                    or not np.allclose(k[2], [0, 0, 1]) or abs(np.linalg.det(k)) < 1e-12):
                raise ValueError('Invalid source pinhole intrinsics')
            memory = selector.update_source(packet, old.memory if old else selector.initial_state(),
                                             old.last_frame if old else None)
            camera.setflags(write=False)
            k.setflags(write=False)
            updates[packet.observer_id] = SourceState(memory, f)
            cameras[packet.observer_id] = CameraState(camera, k, f)
        self.records.update(updates)
        self.cameras.update(cameras)
        for source in updates:
            self.update_counts[source] = self.update_counts.get(source, 0) + 1

    def ages(self, sources, current_frame):
        ages = [current_frame - self.records[source].last_frame for source in sources]
        if any(age < 0 for age in ages):
            raise ValueError('Future source memory is unavailable before selection')
        return ages

    def detach(self):
        self.records = {s: replace(v, memory=v.memory.detach()) for s, v in self.records.items()}
