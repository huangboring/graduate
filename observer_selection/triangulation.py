"""Causal camera geometry and post-acquisition multi-view joint triangulation."""
import math

import numpy as np

from .types import Observation
from .calibration import rigid


def _camera(view):
    if isinstance(view, Observation):
        data = view.backend_context
        return np.asarray(data['local_camera_to_world']), np.asarray(data['local_intrinsics'])
    return np.asarray(view.payload['camera_to_world']), np.asarray(view.payload['intrinsics'])


def _sector(calibration, image_size, radius):
    pose, k = calibration
    width, height = image_size
    forward = pose[:2, 2]
    if np.linalg.norm(forward) < 1e-8:
        return None
    # Full rectified image boundary midpoints; keep principal-point and tilt effects.
    pixels = np.array([[0., (height-1)/2, 1.], [width-1., (height-1)/2, 1.]])
    rays = (pose[:3, :3] @ np.linalg.solve(k, pixels.T)).T[:, :2]
    if np.any(np.linalg.norm(rays, axis=1) < 1e-8):
        return None
    yaw = math.atan2(forward[1], forward[0])
    offsets = np.arctan2(np.sin(np.arctan2(rays[:, 1], rays[:, 0])-yaw),
                         np.cos(np.arctan2(rays[:, 1], rays[:, 0])-yaw))
    low, high = sorted(offsets)
    if not 1e-8 < high-low < math.pi:
        return None  # Non-convex/degenerate horizontal approximation.
    angles = np.linspace(yaw+low, yaw+high, 65)
    base = pose[:2, 3]
    return np.vstack((base, base+radius*np.column_stack((np.cos(angles), np.sin(angles)))))


def camera_geometry(local, source, local_size, source_size, radius=5.0):
    """G9: local/source world positions / radius, overlap, axis dot, sector flag.

    Source calibration MUST be the last acquired calibration, for every source.
    Camera age is supplied separately as f-last_frame; there is no static-camera exception.
    """
    import cv2
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Radius must be positive finite metres')
    for pose, k in (local, source):
        rigid(pose, 'geometry camera')
        if np.shape(k) != (3, 3) or not np.isfinite(k).all() or np.linalg.det(k) <= 0:
            raise ValueError('Invalid camera intrinsics')
    for size in (local_size, source_size):
        if len(size) != 2 or min(size) <= 1:
            raise ValueError('Image size must be (width,height), both greater than one')
    left, right = _sector(local, local_size, radius), _sector(source, source_size, radius)
    overlap = 0.
    computable = left is not None and right is not None
    if computable:
        origin = left[0]
        left, right = (left-origin).astype('f4'), (right-origin).astype('f4')
        area, _ = cv2.intersectConvexConvex(left, right)
        overlap = float(np.clip(area / cv2.contourArea(left), 0., 1.))
    a, b = local[0][:3, 2], source[0][:3, 2]
    dot = float(np.clip(a @ b, -1., 1.))
    return np.array([*(local[0][:3, 3]/radius), *(source[0][:3, 3]/radius),
                     overlap, dot, float(computable)], dtype='f4')


def triangulate_views(views, head_position, head_rotation, scores, min_confidence=.15,
                     min_parallax_deg=2., max_error_px=24.):
    """Use all retained views jointly. Return [13,3] and states 0/1/2."""
    cameras = [_camera(v) for v in views]
    poses = np.stack([c[0] for c in cameras]).astype('f8')
    k = np.stack([c[1] for c in cameras]).astype('f8')
    rotation, centres = poses[:, :3, :3], poses[:, :3, 3]
    xy = np.stack([v.xy for v in views]).astype('f8')
    valid = np.stack([v.valid for v in views]).astype(bool) & np.isfinite(xy).all(-1)
    weights = np.clip(np.asarray(scores, dtype='f8'), 0., 1.)
    valid &= np.isfinite(weights) & (weights >= min_confidence)
    pixels = np.concatenate((np.where(valid[..., None], xy, 0), np.ones((*xy.shape[:2], 1))), -1)
    rays = np.einsum('vij,vkj->vki', rotation @ np.linalg.inv(k), pixels)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    values = np.zeros((13, 3), dtype='f4')
    state = np.zeros(13, dtype='u1')
    max_cos = math.cos(math.radians(min_parallax_deg))
    for joint in range(13):
        indices = np.flatnonzero(valid[:, joint])
        if not len(indices):
            continue
        directions = rays[indices, joint]
        origins = centres[indices]
        ws = weights[indices, joint]
        best = np.argmax(ws)
        endpoint = origins[best] + np.linalg.norm(head_position-origins[best]) * directions[best]
        state[joint] = 1
        if len(indices) >= 2 and np.min(np.abs(directions @ directions.T)) < max_cos:
            # Minimise the weighted squared perpendicular distance to all rays.
            projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
            weighted = ws[:, None, None] * projectors
            system = weighted.sum(0)
            if np.linalg.cond(system) < 1e6:
                point = np.linalg.solve(system, np.einsum('vij,vj->i', weighted, origins))
                camera = np.einsum('vji,vj->vi', rotation[indices], point-origins)
                projected = np.einsum('vij,vj->vi', k[indices], camera)
                if np.all(camera[:, 2] > 1e-6):
                    errors = np.linalg.norm(projected[:, :2] / projected[:, 2:] - xy[indices, joint], axis=1)
                    if np.max(errors) <= max_error_px:
                        endpoint = point
                        state[joint] = 2
        values[joint] = (head_rotation.T @ (endpoint - head_position)) * ws[best]
    return values, state
