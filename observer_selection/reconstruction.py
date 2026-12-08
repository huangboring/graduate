"""Past-only sliding reconstruction context shared by all current-frame alternatives."""
import numpy as np
import torch

from .triangulation import triangulate_views


PROTOCOL = 'causal_last_frame_initial_geometry_pad_v1'


class ReconstructionHistory:
    def __init__(self, data, model, batch_size=16):
        frames, _, _, _, _, self.sparse, self.truth, self.rotations = data
        self.model, self.batch_size = model, batch_size
        initial = frames[0]
        views = (initial.observation, *(initial.packets[s] for s in initial.candidates))
        points, states = triangulate_views(views, self.truth[0, 15], self.rotations[0],
                                           [v.confidence for v in views])
        self.points, self.states = [points], [states]
        # Existing benchmark convention, explicitly recorded; never sent to VSAS.
        self.floor = float(self.truth[0, [10, 11], 2].min())

    def inputs(self, index, alternatives, states):
        if index != len(self.points):
            raise ValueError('Reconstruction alternatives must follow the acquired history')
        points = np.asarray(alternatives, dtype='f4').reshape(-1, 13, 3)
        states = np.asarray(states, dtype='u1').reshape(-1, 13)
        if len(points) != len(states):
            raise ValueError('Geometry alternatives and states must align')
        indices = np.maximum(np.arange(index-self.model.window+1, index+1), 0)
        # Padding uses first-frame initialization, not the candidate or future frames.
        past = np.stack([self.points[int(i)] for i in indices[:-1]]) if len(indices)>1 else np.empty((0,13,3))
        status = np.stack([self.states[int(i)] for i in indices[:-1]]) if len(indices)>1 else np.empty((0,13),dtype='u1')
        geometry = np.concatenate((np.broadcast_to(past, (len(points), *past.shape)), points[:, None]), axis=1)
        flags = np.concatenate((np.broadcast_to(status, (len(points), *status.shape)), states[:, None]), axis=1)
        sparse = self.sparse[np.maximum(indices-1, 0)]
        head = self.truth[indices, 15]
        return sparse, head, geometry, flags

    def predict_inputs(self, inputs):
        sparse, head, points, states = inputs
        outputs = []
        for start in range(0, len(points), self.batch_size):
            p, s = points[start:start+self.batch_size], states[start:start+self.batch_size]
            if hasattr(self.model, 'reconstruct_batch'):
                result = self.model.reconstruct_batch(
                    np.broadcast_to(sparse, (len(p), *sparse.shape)).copy(),
                    np.broadcast_to(head, (len(p), *head.shape)).copy(),
                    p, s, (s != 0).any(-1), self.floor)
            else:  # Lightweight test backends may implement only the public single-window API.
                result = torch.stack([self.model.reconstruct(sparse, head, a, b,
                    (b != 0).any(-1), self.floor) for a, b in zip(p, s)])
            outputs.append(result[:, -1])
        return torch.cat(outputs)

    def predict(self, index, points, states):
        return self.predict_inputs(self.inputs(index, points, states))

    def append(self, index, points, states):
        if index != len(self.points):
            raise ValueError('Acquired reconstruction history must be appended once per frame')
        self.points.append(np.asarray(points, dtype='f4').copy())
        self.states.append(np.asarray(states, dtype='u1').copy())
