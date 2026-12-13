"""Motion analysis from dense optical flow (owner: Motion).

One Farneback flow field per analysis step (Farneback 2003), summarised as an
overall magnitude and a mean direction, and split into the camera's motion
and the motion of things in the scene (`motion_parts`).
"""
from __future__ import annotations

import cv2
import numpy as np


def dense_flow(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Farneback optical flow from `prev_gray` to `gray`, shape (H, W, 2) in pixels."""
    return cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0,
    )


def motion_stats(prev_gray: np.ndarray, gray: np.ndarray, dt: float) -> tuple[float, float, float]:
    """Return (magnitude, dx, dy) of the image motion between two frames `dt` seconds apart.

    All three are in frame widths per second, so they do not depend on the
    analysis resolution or sample rate. dx/dy describe how the image content
    moves (+x right, +y down); a camera panning right gives a negative dx.
    """
    flow = dense_flow(prev_gray, gray)
    scale = 1.0 / (gray.shape[1] * dt)
    magnitude = float(np.linalg.norm(flow, axis=2).mean() * scale)
    dx = float(flow[..., 0].mean() * scale)
    dy = float(flow[..., 1].mean() * scale)
    return magnitude, dx, dy


def camera_model(prev_gray: np.ndarray, flow: np.ndarray):
    """One global motion (shift, turn and zoom) fitted to the flow, or None if the frame has too little detail.

    The fit uses only points with detail (corners), because the flow is unreliable where there is
    none: it reports almost no motion in plain sky, so a pan over a big sky would count as nearly
    still. RANSAC keeps the motion most points agree on, which is the camera's; points that move
    differently (water, people, cars) are left out of the fit (Fischler and Bolles 1981; the same
    idea as in Wang and Schmid 2013).
    """
    points = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=6)
    if points is None or len(points) < 12:
        return None, None
    points = points.reshape(-1, 2).astype(np.float32)
    h, w = prev_gray.shape
    xi = np.clip(points[:, 0].round().astype(int), 0, w - 1)
    yi = np.clip(points[:, 1].round().astype(int), 0, h - 1)
    moved = points + flow[yi, xi]
    model, inliers = cv2.estimateAffinePartial2D(points, moved, method=cv2.RANSAC,
                                                 ransacReprojThreshold=1.0)
    if model is None or inliers is None or int(inliers.sum()) < 8:
        return None, None
    return model, (points, moved)


def motion_parts(prev_gray: np.ndarray, gray: np.ndarray, dt: float) -> dict:
    """Image motion between two frames `dt` seconds apart, whole and split into camera and scene.

    motion, flow_dx, flow_dy   the mean flow over the frame, as in `motion_stats`
    camera, cam_dx, cam_dy     the fitted global motion: its mean size over the frame and its mean
                               direction (+x right, +y down; a camera panning right gives a negative dx)
    scene                      how far points with detail move apart from that global motion

    All in frame widths per second. Without enough detail for a fit, the camera motion falls back
    to the mean flow and the scene motion to zero.
    """
    flow = dense_flow(prev_gray, gray)
    h, w = gray.shape
    scale = 1.0 / (w * dt)
    parts = {"motion": float(np.linalg.norm(flow, axis=2).mean() * scale),
             "flow_dx": float(flow[..., 0].mean() * scale),
             "flow_dy": float(flow[..., 1].mean() * scale)}
    model, pairs = camera_model(prev_gray, flow)
    if model is None:
        parts.update(camera=parts["motion"], cam_dx=parts["flow_dx"], cam_dy=parts["flow_dy"], scene=0.0)
        return parts
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cam_x = model[0, 0] * xs + model[0, 1] * ys + model[0, 2] - xs
    cam_y = model[1, 0] * xs + model[1, 1] * ys + model[1, 2] - ys
    points, moved = pairs
    predicted = points @ model[:, :2].T + model[:, 2]
    parts.update(camera=float(np.hypot(cam_x, cam_y).mean() * scale),
                 cam_dx=float(cam_x.mean() * scale), cam_dy=float(cam_y.mean() * scale),
                 scene=float(np.linalg.norm(moved - predicted, axis=1).mean() * scale))
    return parts
