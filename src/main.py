"""
Main entry point — USV multi-controller trajectory tracking simulation.

Usage:
  python3.10 main.py [--traj circle|lemniscate|straight|waypoints]
                     [--controllers pid,lqr,mpc,mppi]
                     [--animate]
                     [--show]
"""

import sys
import os
import argparse
import numpy as np

# Ensure src/ is on path when run from project root
sys.path.insert(0, os.path.dirname(__file__))

from usv_model         import USVModel
from reference_trajectory import (make_circle, make_lemniscate,
                                   make_straight_line, make_waypoints)
from controllers       import PIDController, LQRController, MPCController, MPPIController
from simulator         import run_simulation
from plotting          import plot_all, create_animation


def parse_args():
    p = argparse.ArgumentParser(description='USV Controller Comparison Simulation')
    p.add_argument('--traj', default='lemniscate',
                   choices=['circle', 'lemniscate', 'straight', 'waypoints'],
                   help='Reference trajectory shape')
    p.add_argument('--controllers', default='pid,lqr,mpc,mppi',
                   help='Comma-separated list: pid,lqr,mpc,mppi')
    p.add_argument('--animate', action='store_true',
                   help='Generate animation (slow — requires ffmpeg or pillow)')
    p.add_argument('--show', action='store_true',
                   help='Display plots interactively (requires display)')
    p.add_argument('--dt', type=float, default=0.05,
                   help='Simulation time step (s)')
    return p.parse_args()


def build_trajectory(name, dt):
    if name == 'circle':
        return make_circle(radius=8.0, speed=0.5, dt=dt)
    elif name == 'lemniscate':
        return make_lemniscate(a=10.0, speed=0.5, dt=dt)
    elif name == 'straight':
        return make_straight_line(length=30.0, heading=0.2, speed=0.5, dt=dt)
    elif name == 'waypoints':
        wps = [(0,0),(10,2),(20,-3),(30,5),(40,0),(50,-5),(60,0)]
        return make_waypoints(wps, speed=0.5, dt=dt)
    else:
        raise ValueError(f"Unknown trajectory: {name}")


def build_controllers(names, usv):
    ctrl_map = {}
    for name in names:
        n = name.strip().lower()
        if n == 'pid':
            ctrl_map['PID'] = PIDController()
        elif n == 'lqr':
            ctrl_map['LQR'] = LQRController(usv)
        elif n == 'mpc':
            ctrl_map['MPC'] = MPCController(usv, horizon=12, dt=0.05)
        elif n == 'mppi':
            ctrl_map['MPPI'] = MPPIController(usv, horizon=25, dt=0.05, K=600, lam=0.8)
        else:
            print(f"  Warning: unknown controller '{n}', skipping.")
    return ctrl_map


def main():
    args = parse_args()
    dt   = args.dt

    print("=" * 60)
    print("  USV Multi-Controller Trajectory Tracking Simulation")
    print("=" * 60)

    # --- Build USV model ---
    usv = USVModel()

    # --- Reference trajectory ---
    print(f"\n[1] Building trajectory: {args.traj}")
    traj = build_trajectory(args.traj, dt)
    print(f"    Duration: {traj.t[-1]:.1f} s  |  Points: {len(traj.t)}")

    # --- Build controllers ---
    ctrl_names = args.controllers.split(',')
    print(f"\n[2] Initialising controllers: {ctrl_names}")
    controllers = build_controllers(ctrl_names, usv)

    # --- Run simulations ---
    results = {}
    print(f"\n[3] Running simulations (dt={dt} s) ...")
    for name, ctrl in controllers.items():
        print(f"  Running {name} ...")
        log = run_simulation(usv, ctrl, traj, dt=dt,
                             controller_name=name, verbose=True)
        results[name] = log

    # --- Metrics table ---
    print("\n[4] Performance Summary")
    print(f"  {'Controller':<10} {'RMSE (m)':>10} {'Max Err (m)':>12} {'Time (s)':>10}")
    print("  " + "-" * 44)
    for name, log in results.items():
        print(f"  {name:<10} {log['rmse']:>10.4f} {log['max_error']:>12.4f}"
              f" {log['computation_time']:>10.2f}")

    # --- Plots ---
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    print(f"\n[5] Generating figures ...")
    plot_all(results, traj, out_dir=out_dir)

    # --- Animation ---
    if args.animate:
        print("[6] Generating animation ...")
        anim_path = os.path.join(out_dir, f'animation_{args.traj}.mp4')
        _, fig_ani = create_animation(results, traj, save_path=anim_path,
                                       fps=20, speed_factor=3)

    # --- Show interactively ---
    if args.show:
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        plt.show()

    print("\n[Done] All outputs saved to:", os.path.abspath(out_dir))


if __name__ == '__main__':
    main()
