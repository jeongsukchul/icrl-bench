"""JAX track data and Frenet helpers."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from icrl_bench.env.spline import CubicSpline2D


def resolve_track_path(name):
    aliases = {"aut": "Spielberg", "esp": "Catalunya", "gbr": "Silverstone", "usa": "Austin"}
    name = aliases.get(str(name).lower(), str(name))
    candidate = Path(name).expanduser()
    if not candidate.is_file():
        root = Path(os.environ.get("SAFE_RACING_TRACKS", "data/tracks"))
        options = [root / (name + ".csv"), root / name / (name + "_centerline.csv")]
        candidate = next((p for p in options if p.is_file()), options[0])
    return candidate.resolve()


def track_source(name):
    path = resolve_track_path(name)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


class JaxTrack(NamedTuple):
    xs: jnp.ndarray
    ys: jnp.ndarray
    ss: jnp.ndarray
    yaws: jnp.ndarray
    curvatures: jnp.ndarray
    widths: jnp.ndarray
    length: float

    @classmethod
    def from_track_name(cls, name: str, track_scale: float = 1.0, reversed: bool = False):
        return cls.from_centerline(resolve_track_path(name), track_scale=track_scale, reversed=reversed)

    @classmethod
    def from_centerline(cls, path, *, track_scale=1.0, reversed=False):
        data = np.loadtxt(path, delimiter=",")
        if data.ndim != 2 or data.shape[1] != 4 or len(data) < 4:
            raise ValueError("Expected centerline CSV columns x,y,right_width,left_width")
        if not np.isfinite(data).all() or not np.isfinite(track_scale) or track_scale <= 0:
            raise ValueError("Finite data and a positive track scale are required")
        xx, yy, right, left = (data[:, i] * track_scale for i in range(4))
        maximum = np.maximum(right, left)
        if np.any((maximum > 0) & (np.abs(right - left) > 0.1 * maximum)):
            raise ValueError("Centerline boundaries must be symmetric within ten percent")
        xx, yy, right, left = (np.append(a, a[0]) for a in (xx, yy, right, left))
        spline = CubicSpline2D(x=xx, y=yy)
        ss = np.arange(0, spline.s[-1], 0.1)
        xy = np.asarray([spline.calc_position(s) for s in ss])
        yaw = np.asarray([spline.calc_yaw(s) for s in ss], np.float32)
        curvature = np.asarray([spline.calc_curvature(s) for s in ss], np.float32)
        nearest = np.argmin(np.hypot(xx[:, None] - xy[None, :, 0], yy[:, None] - xy[None, :, 1]), axis=0)
        xr, yr = xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32)
        wr, wl = right[nearest].astype(np.float32), left[nearest].astype(np.float32)
        ss = ss.astype(np.float32)
        length = float(spline.s[-1])
        if reversed:
            xr, yr = xr[::-1].copy(), yr[::-1].copy()
            ss = (ss[-1] - ss[::-1]).copy()
            yaw = np.arctan2(np.sin(yaw[::-1] + np.pi), np.cos(yaw[::-1] + np.pi))
            curvature = -curvature[::-1].copy()
            wr, wl = wl[::-1].copy(), wr[::-1].copy()
            length = float(CubicSpline2D(x=xr, y=yr).s[-1])
        return cls(*(jnp.asarray(a) for a in (xr, yr, ss, yaw, curvature, wl + wr)), length)

    @property
    def closed_xs(self):
        return jnp.concatenate([self.xs, self.xs[:1]])

    @property
    def closed_ys(self):
        return jnp.concatenate([self.ys, self.ys[:1]])

    @property
    def closed_ss(self):
        return jnp.concatenate([self.ss, jnp.asarray([self.length], dtype=self.ss.dtype)])


def wrap_angle(angle):
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def project_to_centerline(track: JaxTrack, x, y, yaw):
    """Project batched Cartesian poses to approximate Frenet coordinates."""
    pts = jnp.stack([track.closed_xs, track.closed_ys], axis=-1)
    seg_start = pts[:-1]
    seg_end = pts[1:]
    diffs = seg_end - seg_start
    l2s = jnp.sum(diffs * diffs, axis=-1)

    point = jnp.stack([x, y], axis=-1)
    point_to_start = point[..., None, :] - seg_start
    dots = jnp.sum(point_to_start * diffs, axis=-1)
    t = jnp.clip(dots / l2s, 0.0, 1.0)
    projections = seg_start + t[..., None] * diffs
    dist_vec = point[..., None, :] - projections
    dist2 = jnp.sum(dist_vec * dist_vec, axis=-1)
    idx = jnp.argmin(dist2, axis=-1)

    t_best = jnp.take_along_axis(t, idx[..., None], axis=-1)[..., 0]
    dist_best = jnp.sqrt(jnp.take_along_axis(dist2, idx[..., None], axis=-1)[..., 0])
    s_start = track.closed_ss[:-1]
    s_end = track.closed_ss[1:]
    s = s_start[idx] + t_best * (s_end[idx] - s_start[idx])
    s = jnp.mod(s, track.length)

    yaw_track = track.yaws[idx % track.yaws.shape[0]]
    normal = jnp.stack([-jnp.sin(yaw_track), jnp.cos(yaw_track)], axis=-1)
    proj_best = jnp.take_along_axis(projections, idx[..., None, None], axis=-2)[..., 0, :]
    sign = jnp.sign(jnp.sum((point - proj_best) * normal, axis=-1))
    ey = dist_best * sign
    ephi = wrap_angle(yaw - yaw_track)
    return s, ey, ephi, idx


def nearest_by_s(values, ss, query_s):
    s_wrapped = jnp.mod(query_s, ss[-1])
    idx = jnp.argmin(jnp.abs(ss - s_wrapped[..., None]), axis=-1)
    return values[idx]


def sample_lookahead(track: JaxTrack, s, n_points: int = 5, ds: float = 0.5, sparse_widths: bool = True):
    offsets = jnp.arange(1, n_points + 1, dtype=s.dtype) * ds
    s_ahead = s[..., None] + offsets
    curvatures = nearest_by_s(track.curvatures, track.ss, s_ahead)
    widths = nearest_by_s(track.widths, track.ss, s_ahead)
    if sparse_widths:
        widths = jnp.stack([widths[..., 0], widths[..., -1]], axis=-1)
    return curvatures, widths
