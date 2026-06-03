"""
Paper Comparison Simulation
===========================
Runs PID, iLQR, MPC, and MPPI on the same bay navigation scenario
and generates publication-quality figures for the paper.

Bay scenario:
  Start  : (-25, -25)
  Goal   : ( 30,  30)
  Obstacles: 3 islands + wave/wind/current disturbances

Usage:
  python3.10 paper_comparison.py
  python3.10 paper_comparison.py --no-mpc        # skip slow MPC
  python3.10 paper_comparison.py --animate       # save animation
"""

import sys, os, time, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.patches import Circle
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(__file__))

from usv_model            import USVModel
from path_planner         import build_mission_planner
from controllers          import (PIDController, LQRController,
                                   MPCController, MPPIController)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DT          = 0.05      # simulation timestep (s)
SPEED       = 0.5       # reference speed (m/s)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'paper')

# Islands (must match path_planner and Gazebo world)
ISLANDS = [
    (-8,  -5,  6.0, 'SW Island'),
    ( 4,  10,  7.0, 'Central Island'),
    (15,  22,  5.5, 'NE Island'),
]

# Colour palette (colour-blind safe)
STYLE = {
    'PID':  {'color': '#E63946', 'lw': 2.0, 'ls': (0, (6, 2)),    'marker': 'o'},
    'iLQR': {'color': '#457B9D', 'lw': 2.0, 'ls': (0, (4, 2, 1, 2)), 'marker': 's'},
    'MPC':  {'color': '#2A9D8F', 'lw': 2.0, 'ls': (0, (2, 1)),    'marker': '^'},
    'MPPI': {'color': '#E9C46A', 'lw': 2.4, 'ls': 'solid',         'marker': 'D'},
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 130,
    'axes.grid': True,
    'grid.alpha': 0.3,
})


# ─────────────────────────────────────────────────────────────────────────────
# Simulation runner
# ─────────────────────────────────────────────────────────────────────────────

def angle_wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def run_one(name, controller, usv, traj, dt=DT):
    """Run closed-loop simulation for one controller. Returns metrics dict."""
    n_steps = len(traj.t) - 1
    logs = {k: np.zeros(n_steps + 1) for k in
            ['t', 'x', 'y', 'psi', 'u', 'v', 'r', 'cte', 'psi_e', 'u_e']}
    logs['tau'] = np.zeros((n_steps + 1, 3))

    # Start at trajectory origin with small velocity
    ref0, u0 = traj.at(0.0)
    state = np.array([ref0[0], ref0[1], ref0[2], u0 * 0.7, 0.0, 0.0])
    controller.reset()

    times = []
    t_wall_start = time.time()

    for i in range(n_steps + 1):
        t = i * dt
        ref_eta, ref_u_d = traj.at(t)

        # Log state
        logs['t'][i]   = t
        logs['x'][i]   = state[0]
        logs['y'][i]   = state[1]
        logs['psi'][i] = state[2]
        logs['u'][i]   = state[3]
        logs['v'][i]   = state[4]
        logs['r'][i]   = state[5]

        dx, dy = state[0] - ref_eta[0], state[1] - ref_eta[1]
        logs['cte'][i]   = np.hypot(dx, dy)
        logs['psi_e'][i] = angle_wrap(state[2] - ref_eta[2])
        logs['u_e'][i]   = state[3] - ref_u_d

        if i >= n_steps:
            break

        # Compute control
        t0c = time.perf_counter()
        try:
            sig = controller.compute.__code__.co_varnames[
                  :controller.compute.__code__.co_argcount]
            if 'ref_trajectory' in sig:
                tau = controller.compute(state, traj, t, dt)
            else:
                tau = controller.compute(state, ref_eta, ref_u_d, dt)
        except Exception as e:
            print(f"  [{name}] Controller error at t={t:.2f}: {e}")
            tau = np.zeros(3)

        times.append(time.perf_counter() - t0c)
        logs['tau'][i] = tau

        state = usv.step(state, tau, t, dt)

        # Guard NaN
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            state[:3] = logs['x'][i], logs['y'][i], logs['psi'][i]
            state[3:] = 0.0

    wall = time.time() - t_wall_start
    logs['rmse']         = np.sqrt(np.mean(logs['cte'] ** 2))
    logs['max_cte']      = logs['cte'].max()
    logs['mean_cte']     = logs['cte'].mean()
    logs['rmse_psi']     = np.sqrt(np.mean(logs['psi_e'] ** 2))
    logs['ctrl_effort']  = np.mean(np.abs(logs['tau'][:, 0]))
    logs['comp_time_ms'] = np.mean(times) * 1000
    logs['total_wall']   = wall

    # Path length
    dx = np.diff(logs['x']); dy = np.diff(logs['y'])
    logs['path_length']  = np.sum(np.hypot(dx, dy))

    print(f"  [{name:>5}]  RMSE={logs['rmse']:.3f}m  "
          f"max={logs['max_cte']:.3f}m  "
          f"ctrl={logs['ctrl_effort']:.2f}N  "
          f"t_ctrl={logs['comp_time_ms']:.2f}ms  "
          f"wall={wall:.1f}s")
    return logs


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def _island_patch(ax, x, y, r, alpha=0.25):
    """Draw semi-transparent island circle on axis."""
    ax.add_patch(Circle((x, y), r, color='#8B7355', alpha=alpha, zorder=1))
    ax.add_patch(Circle((x, y), r, color='#8B7355', fill=False,
                         lw=1.2, alpha=0.6, zorder=2))


def fig_trajectory(results, traj, save_path):
    """Main XY trajectory comparison — the centrepiece figure."""
    fig, ax = plt.subplots(figsize=(10, 10))

    # Islands
    for x, y, r, label in ISLANDS:
        _island_patch(ax, x, y, r, alpha=0.30)
        ax.text(x, y, label, ha='center', va='center',
                fontsize=8, color='#5C4B2A', fontweight='bold', zorder=3)

    # Reference path
    ax.plot(traj.x, traj.y, 'k--', lw=1.8, alpha=0.5,
            label='A* Reference Path', zorder=4)

    # Start / Goal markers
    ax.plot(traj.x[0],  traj.y[0],  'g^', ms=14, zorder=10,
            label='Start (−25,−25)')
    ax.plot(traj.x[-1], traj.y[-1], 'r*', ms=16, zorder=10,
            label='Goal  ( 30, 30)')

    # Controller trajectories
    for name, log in results.items():
        s = STYLE[name]
        ax.plot(log['x'], log['y'],
                color=s['color'], lw=s['lw'], linestyle=s['ls'],
                label=f"{name}  (RMSE={log['rmse']:.3f} m)", zorder=5)

    ax.set_xlabel('x  (m)')
    ax.set_ylabel('y  (m)')
    ax.set_title('USV Bay Navigation — Trajectory Comparison', fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.set_aspect('equal')
    ax.set_xlim(-32, 37); ax.set_ylim(-32, 37)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    print(f"  Saved: {save_path}")
    plt.close(fig)


def fig_tracking_errors(results, save_path):
    """3-panel tracking errors over time."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    panels = [
        ('cte',   'Cross-Track Error (m)',  'Tracking Accuracy'),
        ('psi_e', 'Heading Error (rad)',     ''),
        ('u',     'Surge Speed (m/s)',       ''),
    ]

    for ax, (key, ylabel, title) in zip(axes, panels):
        for name, log in results.items():
            s = STYLE[name]
            ax.plot(log['t'], log[key],
                    color=s['color'], lw=s['lw'], linestyle=s['ls'],
                    label=name)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title, fontweight='bold')
        if key == 'psi_e':
            ax.axhline(0, color='k', lw=0.8, ls='--')
        if key == 'cte':
            ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Heading Error (rad)')

    # Reference speed line
    axes[2].axhline(SPEED, color='k', lw=1.0, ls='--',
                    alpha=0.6, label='Reference speed')
    axes[2].legend(loc='lower right')

    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    print(f"  Saved: {save_path}")
    plt.close(fig)


def fig_control_inputs(results, save_path):
    """3-panel control forces/moment."""
    labels = ['Surge Force X (N)', 'Sway Force Y (N)', 'Yaw Moment N (N·m)']
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for j, (ax, ylabel) in enumerate(zip(axes, labels)):
        for name, log in results.items():
            s = STYLE[name]
            ax.plot(log['t'][:-1], log['tau'][:-1, j],
                    color=s['color'], lw=1.5, linestyle=s['ls'],
                    label=name)
        ax.set_ylabel(ylabel)
        if j == 0:
            ax.set_title('Control Input Comparison', fontweight='bold')
            ax.legend(loc='upper right')
        ax.axhline(0, color='k', lw=0.6, ls='--', alpha=0.4)

    axes[-1].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    print(f"  Saved: {save_path}")
    plt.close(fig)


def fig_metrics_table(results, save_path):
    """4-panel bar chart + printed LaTeX table."""
    names  = list(results.keys())
    colors = [STYLE[n]['color'] for n in names]
    metrics = {
        'RMSE (m)':             [results[n]['rmse']         for n in names],
        'Max CTE (m)':          [results[n]['max_cte']      for n in names],
        'Ctrl Effort (N)':      [results[n]['ctrl_effort']  for n in names],
        'Avg Compute (ms)':     [results[n]['comp_time_ms'] for n in names],
    }

    fig, axes = plt.subplots(1, 4, figsize=(15, 5))
    for ax, (title, vals) in zip(axes, metrics.items()):
        bars = ax.bar(names, vals, color=colors, edgecolor='k', linewidth=0.7)
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(title.split('(')[-1].rstrip(')') if '(' in title else '')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() * 1.03,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    fig.suptitle('Controller Performance Summary — Bay Navigation',
                 fontweight='bold', fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    print(f"  Saved: {save_path}")
    plt.close(fig)

    # Print LaTeX table
    print("\n  LaTeX Table:")
    print("  \\begin{tabular}{lcccc}")
    print("  Controller & RMSE (m) & Max CTE (m) & Ctrl Effort (N) & Compute (ms) \\\\")
    print("  \\hline")
    for n in names:
        r = results[n]
        print(f"  {n} & {r['rmse']:.3f} & {r['max_cte']:.3f} & "
              f"{r['ctrl_effort']:.2f} & {r['comp_time_ms']:.2f} \\\\")
    print("  \\end{tabular}")


def fig_combined_dashboard(results, traj, save_path):
    """
    Single-figure dashboard combining trajectory + error + metrics.
    Suitable for a paper figure with subfigures.
    """
    fig = plt.figure(figsize=(18, 12))
    gs  = GridSpec(3, 3, figure=fig, hspace=0.38, wspace=0.35)

    # (a) Trajectory — spans 2 rows
    ax_traj = fig.add_subplot(gs[:2, 0])
    for x, y, r, label in ISLANDS:
        _island_patch(ax_traj, x, y, r, alpha=0.30)
        ax_traj.text(x, y+0.5, label.split()[0], ha='center',
                     fontsize=7, color='#5C4B2A', fontweight='bold')
    ax_traj.plot(traj.x, traj.y, 'k--', lw=1.5, alpha=0.5, label='Reference')
    ax_traj.plot(traj.x[0], traj.y[0], 'g^', ms=12, zorder=10)
    ax_traj.plot(traj.x[-1], traj.y[-1], 'r*', ms=14, zorder=10)
    for name, log in results.items():
        s = STYLE[name]
        ax_traj.plot(log['x'], log['y'], color=s['color'],
                     lw=s['lw'], linestyle=s['ls'], label=name)
    ax_traj.set_xlabel('x (m)'); ax_traj.set_ylabel('y (m)')
    ax_traj.set_title('(a) Trajectory', fontweight='bold')
    ax_traj.set_aspect('equal')
    ax_traj.legend(loc='upper left', fontsize=8)
    ax_traj.set_xlim(-32, 37); ax_traj.set_ylim(-32, 37)

    # (b) CTE
    ax_cte = fig.add_subplot(gs[0, 1])
    for name, log in results.items():
        s = STYLE[name]
        ax_cte.plot(log['t'], log['cte'], color=s['color'],
                    lw=1.8, linestyle=s['ls'])
    ax_cte.set_ylabel('CTE (m)'); ax_cte.set_title('(b) Cross-Track Error',
                                                     fontweight='bold')
    ax_cte.legend(loc='upper right', fontsize=8)

    # (c) Heading error
    ax_psi = fig.add_subplot(gs[1, 1], sharex=ax_cte)
    for name, log in results.items():
        s = STYLE[name]
        ax_psi.plot(log['t'], np.degrees(log['psi_e']),
                    color=s['color'], lw=1.8, linestyle=s['ls'])
    ax_psi.axhline(0, color='k', lw=0.8, ls='--', alpha=0.5)
    ax_psi.set_ylabel('ψ error (°)')
    ax_psi.set_title('(c) Heading Error', fontweight='bold')
    ax_psi.set_xlabel('Time (s)')

    # (d) Surge speed
    ax_u = fig.add_subplot(gs[0, 2], sharex=ax_cte)
    for name, log in results.items():
        s = STYLE[name]
        ax_u.plot(log['t'], log['u'], color=s['color'],
                  lw=1.8, linestyle=s['ls'])
    ax_u.axhline(SPEED, color='k', lw=1.0, ls='--', alpha=0.5,
                 label='Reference')
    ax_u.set_ylabel('Surge u (m/s)')
    ax_u.set_title('(d) Surge Speed', fontweight='bold')

    # (e) Surge force
    ax_X = fig.add_subplot(gs[1, 2], sharex=ax_cte)
    for name, log in results.items():
        s = STYLE[name]
        ax_X.plot(log['t'][:-1], log['tau'][:-1, 0],
                  color=s['color'], lw=1.5, linestyle=s['ls'])
    ax_X.set_ylabel('Surge Force X (N)')
    ax_X.set_title('(e) Surge Force', fontweight='bold')
    ax_X.set_xlabel('Time (s)')

    # (f) Metrics bar chart
    ax_bar = fig.add_subplot(gs[2, :])
    names  = list(results.keys())
    x_pos  = np.arange(len(names))
    width  = 0.2
    metric_sets = [
        ('RMSE (m)',    [results[n]['rmse']        for n in names], 0),
        ('Max CTE (m)', [results[n]['max_cte']     for n in names], 1),
        ('Ctrl (N)',    [results[n]['ctrl_effort'] for n in names], 2),
        ('Time (ms)',   [results[n]['comp_time_ms'] for n in names], 3),
    ]
    bar_colors = ['#4E79A7','#F28E2B','#E15759','#76B7B2']
    for (label, vals, offset), bc in zip(metric_sets, bar_colors):
        bars = ax_bar.bar(x_pos + offset*width, vals, width,
                          label=label, color=bc, edgecolor='k', lw=0.5)
        for bar, val in zip(bars, vals):
            ax_bar.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height()*1.02, f'{val:.2f}',
                        ha='center', va='bottom', fontsize=7, rotation=45)

    ax_bar.set_xticks(x_pos + 1.5*width)
    ax_bar.set_xticklabels(names, fontsize=12)
    ax_bar.set_title('(f) Performance Metrics Summary', fontweight='bold')
    ax_bar.legend(loc='upper right')
    ax_bar.set_ylabel('Value')

    fig.suptitle('USV Bay Navigation — Controller Comparison\n'
                 'Start (−25,−25) → Goal (30,30)  |  3 Islands  |  '
                 'Wave/Wind/Current Disturbances',
                 fontweight='bold', fontsize=13)

    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def fig_animation(results, traj, save_path, fps=15, speed_factor=5):
    """Animated comparison — all 4 controllers simultaneously."""
    fig, ax = plt.subplots(figsize=(10, 10))

    for x, y, r, label in ISLANDS:
        _island_patch(ax, x, y, r)
        ax.text(x, y, label, ha='center', va='center',
                fontsize=8, color='#5C4B2A', fontweight='bold')

    ax.plot(traj.x, traj.y, 'k--', lw=1.5, alpha=0.4)
    ax.plot(traj.x[0],  traj.y[0],  'g^', ms=14, zorder=10)
    ax.plot(traj.x[-1], traj.y[-1], 'r*', ms=16, zorder=10)
    ax.set_xlim(-32, 37); ax.set_ylim(-32, 37)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title('USV Bay Navigation — Real-time Comparison')

    names  = list(results.keys())
    trails = {n: ax.plot([], [], color=STYLE[n]['color'],
                         lw=STYLE[n]['lw'], linestyle=STYLE[n]['ls'],
                         label=n)[0]
              for n in names}
    dots   = {n: ax.plot([], [], 'o', color=STYLE[n]['color'],
                         ms=8, zorder=8)[0]
              for n in names}

    ax.legend(loc='upper left')
    time_text = ax.text(0.02, 0.96, '', transform=ax.transAxes,
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    n_total = max(len(results[n]['t']) for n in names)

    def update(frame):
        idx = min(frame * speed_factor, n_total - 1)
        for n in names:
            log  = results[n]
            i    = min(idx, len(log['t']) - 1)
            trails[n].set_data(log['x'][:i+1], log['y'][:i+1])
            dots[n].set_data([log['x'][i]], [log['y'][i]])
        t_now = results[names[0]]['t'][min(idx, len(results[names[0]]['t'])-1)]
        time_text.set_text(f't = {t_now:.1f} s')
        return list(trails.values()) + list(dots.values()) + [time_text]

    n_frames = n_total // speed_factor
    ani = animation.FuncAnimation(fig, update, frames=n_frames,
                                  interval=1000/fps, blit=False)

    try:
        ani.save(save_path.replace('.gif', '.mp4'),
                 writer=animation.FFMpegWriter(fps=fps, bitrate=1500))
        print(f"  Saved animation: {save_path.replace('.gif', '.mp4')}")
    except Exception:
        try:
            ani.save(save_path, writer='pillow', fps=fps)
            print(f"  Saved animation: {save_path}")
        except Exception as e:
            print(f"  Animation save failed: {e}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-mpc',   action='store_true')
    parser.add_argument('--no-mppi',  action='store_true')
    parser.add_argument('--animate',  action='store_true')
    parser.add_argument('--dt',       type=float, default=DT)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 65)
    print("  USV Bay Navigation — Controller Comparison")
    print("  Start: (-25,-25)  →  Goal: (30,30)")
    print("  Disturbances: waves + wind + ocean current")
    print("=" * 65)

    # ── Build shared assets ──────────────────────────────────────────
    usv = USVModel()
    print(f"\n[1] Building A* trajectory (speed={SPEED} m/s) ...")
    _, traj, raw_wps = build_mission_planner(speed=SPEED, dt=args.dt)
    print(f"    Duration: {traj.t[-1]:.1f} s  |  Waypoints: {len(raw_wps)}")

    # ── Build controllers ────────────────────────────────────────────
    print("\n[2] Initialising controllers ...")
    controllers = {}
    controllers['PID']  = PIDController()
    controllers['iLQR'] = LQRController(usv)

    if not args.no_mpc:
        print("    MPC (CasADi IPOPT, horizon=10, dt=0.1) ...")
        mpc = MPCController(usv, horizon=10, dt=0.1)
        controllers['MPC'] = mpc

    if not args.no_mppi:
        print("    MPPI (K=600, horizon=25) ...")
        mppi = MPPIController(usv, horizon=25, dt=args.dt, K=600, lam=0.8)
        mppi.obstacles = [(x, y, r) for x, y, r, _ in ISLANDS]
        controllers['MPPI'] = mppi

    # ── Run simulations ──────────────────────────────────────────────
    print(f"\n[3] Running simulations (dt={args.dt} s) ...")
    results = {}
    for name, ctrl in controllers.items():
        print(f"  → {name} ...")
        results[name] = run_one(name, ctrl, usv, traj, dt=args.dt)

    # ── Summary ─────────────────────────────────────────────────────
    print(f"\n[4] Performance Summary")
    print(f"  {'Controller':<8} {'RMSE':>8} {'MaxCTE':>8} "
          f"{'MeanCTE':>9} {'Ctrl(N)':>9} {'ms/step':>9}")
    print("  " + "-" * 55)
    for n, log in results.items():
        print(f"  {n:<8} {log['rmse']:>8.4f} {log['max_cte']:>8.4f} "
              f"{log['mean_cte']:>9.4f} {log['ctrl_effort']:>9.4f} "
              f"{log['comp_time_ms']:>9.3f}")

    # ── Save raw results ─────────────────────────────────────────────
    np.save(os.path.join(RESULTS_DIR, 'results.npy'),
            results, allow_pickle=True)

    # ── Generate figures ─────────────────────────────────────────────
    print(f"\n[5] Saving figures to: {RESULTS_DIR}/")

    fig_trajectory(results, traj,
                   os.path.join(RESULTS_DIR, '01_trajectories.png'))
    fig_tracking_errors(results,
                        os.path.join(RESULTS_DIR, '02_tracking_errors.png'))
    fig_control_inputs(results,
                       os.path.join(RESULTS_DIR, '03_control_inputs.png'))
    fig_metrics_table(results,
                      os.path.join(RESULTS_DIR, '04_metrics_bar.png'))
    fig_combined_dashboard(results, traj,
                           os.path.join(RESULTS_DIR, '05_dashboard.png'))

    if args.animate:
        print("  Generating animation ...")
        fig_animation(results, traj,
                      os.path.join(RESULTS_DIR, '06_animation.gif'))

    print(f"\n[Done] All results in: {os.path.abspath(RESULTS_DIR)}")


if __name__ == '__main__':
    main()
