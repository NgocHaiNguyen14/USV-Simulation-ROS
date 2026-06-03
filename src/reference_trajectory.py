"""
Reference trajectory generators for USV simulation.
Supports: straight line, circle, figure-8 (lemniscate), and custom waypoints.
"""

import numpy as np


def _angle_wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


class Trajectory:
    """Container: time series of desired (x, y, psi, u_d)."""

    def __init__(self, t, x, y, psi, u_d):
        self.t   = t
        self.x   = x
        self.y   = y
        self.psi = psi
        self.u_d = u_d  # desired surge speed (m/s)

    def at(self, t_query):
        """Linearly interpolate the reference at arbitrary time."""
        idx = np.searchsorted(self.t, t_query) - 1
        idx = np.clip(idx, 0, len(self.t) - 2)
        alpha = (t_query - self.t[idx]) / (self.t[idx+1] - self.t[idx] + 1e-12)
        x   = self.x[idx]   + alpha*(self.x[idx+1]   - self.x[idx])
        y   = self.y[idx]   + alpha*(self.y[idx+1]   - self.y[idx])
        psi = self.psi[idx] + alpha*_angle_wrap(self.psi[idx+1] - self.psi[idx])
        u_d = self.u_d[idx] + alpha*(self.u_d[idx+1] - self.u_d[idx])
        return np.array([x, y, psi]), u_d


def make_circle(radius=8.0, speed=0.5, dt=0.05):
    """Circular trajectory centred at origin."""
    omega  = speed / radius
    T_full = 2*np.pi / omega
    t = np.arange(0, T_full + dt, dt)
    x   =  radius * np.sin(omega * t)
    y   = -radius * (1 - np.cos(omega * t))
    psi = omega * t
    psi = np.array([_angle_wrap(p) for p in psi])
    u_d = np.full_like(t, speed)
    return Trajectory(t, x, y, psi, u_d)


def make_lemniscate(a=10.0, speed=0.6, dt=0.05):
    """Figure-8 (Bernoulli lemniscate) trajectory."""
    # Parametric: x = a*sin(s), y = a*sin(s)*cos(s)
    # Arc-length re-parameterise to constant speed
    N_pts = 2000
    s = np.linspace(0, 2*np.pi, N_pts)
    xp = a * np.sin(s)
    yp = a * np.sin(s) * np.cos(s)

    # Compute cumulative arc length
    dx = np.diff(xp); dy = np.diff(yp)
    ds = np.sqrt(dx**2 + dy**2)
    arc = np.concatenate([[0], np.cumsum(ds)])
    total_arc = arc[-1]
    T_full = total_arc / speed
    t = np.arange(0, T_full + dt, dt)

    # Interpolate spatial path by arc-length
    arc_query = (t / T_full) * total_arc
    x_ref = np.interp(arc_query, arc, xp)
    y_ref = np.interp(arc_query, arc, yp)

    # Heading = tangent angle
    psi_ref = np.zeros_like(t)
    for i in range(len(t)-1):
        psi_ref[i] = np.arctan2(y_ref[i+1]-y_ref[i], x_ref[i+1]-x_ref[i])
    psi_ref[-1] = psi_ref[-2]

    u_d = np.full_like(t, speed)
    return Trajectory(t, x_ref, y_ref, psi_ref, u_d)


def make_straight_line(length=30.0, heading=0.0, speed=0.5, dt=0.05):
    """Straight-line trajectory."""
    T_full = length / speed
    t = np.arange(0, T_full + dt, dt)
    x = speed * np.cos(heading) * t
    y = speed * np.sin(heading) * t
    psi = np.full_like(t, heading)
    u_d = np.full_like(t, speed)
    return Trajectory(t, x, y, psi, u_d)


def make_waypoints(wps, speed=0.5, dt=0.05):
    """
    Smooth trajectory through a list of (x, y) waypoints.
    Headings computed from finite differences.
    """
    wps = np.array(wps)
    segments = [np.linalg.norm(wps[i+1]-wps[i]) for i in range(len(wps)-1)]
    total = sum(segments)
    T_full = total / speed

    t_list, x_list, y_list, psi_list = [0.0], [wps[0,0]], [wps[0,1]], [0.0]
    t_acc = 0.0
    for i in range(len(wps)-1):
        seg_len = segments[i]
        seg_t   = seg_len / speed
        heading = np.arctan2(wps[i+1,1]-wps[i,1], wps[i+1,0]-wps[i,0])
        n_steps = max(int(seg_t / dt), 1)
        for k in range(1, n_steps+1):
            frac = k / n_steps
            t_list.append(t_acc + frac*seg_t)
            x_list.append(wps[i,0] + frac*(wps[i+1,0]-wps[i,0]))
            y_list.append(wps[i,1] + frac*(wps[i+1,1]-wps[i,1]))
            psi_list.append(heading)
        t_acc += seg_t

    t = np.array(t_list)
    u_d = np.full_like(t, speed)
    return Trajectory(t, np.array(x_list), np.array(y_list),
                      np.array(psi_list), u_d)
