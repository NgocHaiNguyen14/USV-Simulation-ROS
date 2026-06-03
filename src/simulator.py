"""
Simulation runner: runs a single controller on a given trajectory
and returns logged data.
"""

import numpy as np
import time


def run_simulation(usv_model, controller, trajectory, dt=0.05,
                   controller_name='', verbose=True):
    """
    Run closed-loop simulation.

    Returns dict with:
      t, x, y, psi, u, v, r, tau, xe, ye, psi_e, cross_track_e
    """
    t_end = trajectory.t[-1]
    n_steps = int(t_end / dt)

    # Storage
    log = {
        't':   np.zeros(n_steps + 1),
        'x':   np.zeros(n_steps + 1),
        'y':   np.zeros(n_steps + 1),
        'psi': np.zeros(n_steps + 1),
        'u':   np.zeros(n_steps + 1),
        'v':   np.zeros(n_steps + 1),
        'r':   np.zeros(n_steps + 1),
        'tau': np.zeros((n_steps + 1, 3)),
        'xe':  np.zeros(n_steps + 1),
        'ye':  np.zeros(n_steps + 1),
        'psi_e': np.zeros(n_steps + 1),
        'cte': np.zeros(n_steps + 1),  # cross-track error
        'x_ref': np.zeros(n_steps + 1),
        'y_ref': np.zeros(n_steps + 1),
        'psi_ref': np.zeros(n_steps + 1),
    }

    # Initial state: start at trajectory start with small speed perturbation
    ref_eta0, u0 = trajectory.at(0.0)
    state = np.array([ref_eta0[0], ref_eta0[1], ref_eta0[2], u0*0.7, 0.0, 0.0])

    controller.reset()

    wall_start = time.time()

    for i in range(n_steps + 1):
        t = i * dt
        ref_eta, ref_u_d = trajectory.at(t)

        # Store state
        log['t'][i]   = t
        log['x'][i]   = state[0]
        log['y'][i]   = state[1]
        log['psi'][i] = state[2]
        log['u'][i]   = state[3]
        log['v'][i]   = state[4]
        log['r'][i]   = state[5]
        log['x_ref'][i]   = ref_eta[0]
        log['y_ref'][i]   = ref_eta[1]
        log['psi_ref'][i] = ref_eta[2]

        # Tracking errors
        log['xe'][i]    = state[0] - ref_eta[0]
        log['ye'][i]    = state[1] - ref_eta[1]
        log['psi_e'][i] = _angle_wrap(state[2] - ref_eta[2])
        log['cte'][i]   = np.hypot(log['xe'][i], log['ye'][i])

        if i >= n_steps:
            break

        # Compute control
        if hasattr(controller, 'compute'):
            sig = controller.compute.__code__.co_varnames[:controller.compute.__code__.co_argcount]
            if 'ref_trajectory' in sig:
                # MPC / MPPI style
                tau = controller.compute(state, trajectory, t, dt)
            else:
                # PID / LQR style
                tau = controller.compute(state, ref_eta, ref_u_d, dt)
        else:
            tau = np.zeros(3)

        log['tau'][i] = tau

        # Integrate dynamics
        state = usv_model.step(state, tau, t, dt)

    elapsed = time.time() - wall_start
    if verbose:
        rmse = np.sqrt(np.mean(log['cte']**2))
        max_e = log['cte'].max()
        print(f"  [{controller_name:>6}]  RMSE={rmse:.3f}m  max={max_e:.3f}m  wall={elapsed:.1f}s")

    log['rmse'] = np.sqrt(np.mean(log['cte']**2))
    log['max_error'] = log['cte'].max()
    log['computation_time'] = elapsed
    return log


def _angle_wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi
