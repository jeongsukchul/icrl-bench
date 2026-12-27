"""Periodic centerline spline; derived from Gym-Khana (MIT, see NOTICE)."""

from typing import Optional

import numpy as np
from scipy import interpolate


class CubicSpline2D:
    """
    Cubic CubicSpline2D class.

    Attributes
    ----------
    s : list
        cumulative distance along the data points.
    sx : CubicSpline1D
        cubic spline for x coordinates.
    sy : CubicSpline1D
        cubic spline for y coordinates.
    """

    def __init__(
        self,
        x,
        y,
        psis: Optional[np.ndarray] = None,
        ks: Optional[np.ndarray] = None,
        vxs: Optional[np.ndarray] = None,
        axs: Optional[np.ndarray] = None,
        ss: Optional[np.ndarray] = None,
    ):
        self.xs = x
        self.ys = y
        input_vals = [x, y, psis, ks, vxs, axs, ss]
        need_closure = False
        for input_val in input_vals:
            if input_val is not None:
                if not input_val[-1] == input_val[0]:
                    need_closure = True
                    break

        def close_with_constructor(input_val, constructor, closed_path):
            """
            If the input value is not None, return it.
            Otherwise, return the constructor, with closure if necessary.

            Parameters
            ----------
            input_val : np.ndarray | None
                The input value from the user.
            constructor : np.ndarray
                The constructor to use if the input value is None.
            closed_path : bool
                Indicator whether the orirignal path is closed.
            """
            if input_val is not None:
                return input_val
            else:
                temp_ret = constructor
                if closed_path:
                    temp_ret[-1] = temp_ret[0]
                return temp_ret

        self.psis = close_with_constructor(psis, self._calc_yaw_from_xy(x, y), not need_closure)
        self.ks = close_with_constructor(ks, self._calc_kappa_from_xy(x, y), not need_closure)
        self.vxs = close_with_constructor(vxs, np.ones_like(x), not need_closure)
        self.axs = close_with_constructor(axs, np.zeros_like(x), not need_closure)
        self.ss = close_with_constructor(ss, self.__calc_s(x, y), not need_closure)
        psis_spline = close_with_constructor(psis, self._calc_yaw_from_xy(x, y), not need_closure)
        cosines_spline = np.cos(psis_spline)
        sines_spline = np.sin(psis_spline)
        ks_spline = close_with_constructor(ks, self._calc_kappa_from_xy(x, y), not need_closure)
        vxs_spline = close_with_constructor(vxs, np.zeros_like(x), not need_closure)
        axs_spline = close_with_constructor(axs, np.zeros_like(x), not need_closure)
        self.points = np.c_[self.xs, self.ys, cosines_spline, sines_spline, ks_spline, vxs_spline, axs_spline]
        if need_closure:
            self.points = np.vstack((self.points, self.points[0]))
        if ss is not None:
            self.s = ss
        else:
            self.s = self.__calc_s(self.points[:, 0], self.points[:, 1])
        self.s_interval = (self.s[-1] - self.s[0]) / len(self.s)
        self.spline = interpolate.CubicSpline(self.s, self.points, bc_type="periodic")
        self.spline_x = np.array(self.spline.x)
        self.spline_c = np.array(self.spline.c)

    def find_segment_for_s(self, x):
        return (x / (self.spline.x[-1] + self.s_interval) * (len(self.spline_x) - 1)).astype(int)

    def predict_with_spline(self, point, segment, state_index=0):
        exp_x = ((point - self.spline.x[segment % len(self.spline.x)]) ** np.arange(4)[::-1])[:, None]
        vec = self.spline.c[:, segment % self.spline.c.shape[1], state_index]
        point = vec.dot(exp_x)
        return np.asarray(point)

    def __calc_s(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Calc cumulative distance.

        Parameters
        ----------
        x : list
            x coordinates for data points.
        y : list
            y coordinates for data points.

        Returns
        -------
        s : np.ndarray
            cumulative distance along the data points.
        """
        dx = np.diff(x)
        dy = np.diff(y)
        self.ds = np.hypot(dx, dy)
        s = [0]
        s.extend(np.cumsum(self.ds))
        return np.array(s)

    def _calc_yaw_from_xy(self, x, y):
        dx_dt = np.gradient(x)
        dy_dt = np.gradient(y)
        heading = np.arctan2(dy_dt, dx_dt)
        return heading

    def _calc_kappa_from_xy(self, x, y):
        dx_dt = np.gradient(x)
        dy_dt = np.gradient(y)
        d2x_dt2 = np.gradient(dx_dt)
        d2y_dt2 = np.gradient(dy_dt)
        curvature = -(d2x_dt2 * dy_dt - dx_dt * d2y_dt2) / (dx_dt * dx_dt + dy_dt * dy_dt) ** 1.5
        return curvature

    def calc_position(self, s: float) -> np.ndarray:
        """
        Calc position at the given s.

        Parameters
        ----------
        s : float
            distance from the start point. if `s` is outside the data point's
            range, return None.

        Returns
        -------
        x : float | None
            x position for given s.
        y : float | None
            y position for given s.
        """
        segment = self.find_segment_for_s(s)
        x = self.predict_with_spline(s, segment, 0)[0]
        y = self.predict_with_spline(s, segment, 1)[0]
        return (x, y)

    def calc_curvature(self, s: float) -> Optional[float]:
        """
        Calc curvature at the given s.

        Parameters
        ----------
        s : float
            distance from the start point. if `s` is outside the data point's
            range, return None.

        Returns
        -------
        k : float
            curvature for given s.
        """
        dx, dy = self.spline(s, 1)[:2]
        ddx, ddy = self.spline(s, 2)[:2]
        k = (ddy * dx - ddx * dy) / (dx**2 + dy**2) ** (3 / 2)
        return k

    def calc_yaw(self, s: float) -> Optional[float]:
        """
        Calc yaw angle at the given s.

        Parameters
        ----------
        s : float
            distance from the start point. If `s` is outside the data point's range, return None.

        Returns
        -------
        yaw : float
            yaw angle (tangent vector) for given s.
        """
        dx, dy = self.spline(s, 1)[:2]
        yaw = np.arctan2(dy, dx)
        yaw = yaw % (2 * np.pi)
        return yaw
