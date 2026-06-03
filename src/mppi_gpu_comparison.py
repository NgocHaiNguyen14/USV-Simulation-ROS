"""
MPPI GPU vs CPU Comparison
==========================
Runs PID, iLQR, MPPI-CPU, and MPPI-GPU on the same bay navigation scenario
and generates publication-quality figures highlighting the GPU speedup.

Controllers compared:
  PID       — cascade LOS baseline
  iLQR      — LQR with body-frame error (fast, linear)
  MPPI-CPU  — K=600 samples, numpy rollout
  MPPI-GPU  — K=2000 samples, CuPy GPU rollout (falls back to CPU if unavailable)

Bay scenario (same as paper_comparison.py):
  Start  : (-25, -25)
  Goal   : ( 30,  30)
  Obstacles: 3 islands + wave/wind/current disturbances

Usage:
  python3.10 mppi_gpu_comparison.py
  python3.10 mppi_gpu_comparison.py --animate
  python3.10 mppi_gpu_comparison.py --k-cpu 600 --k-gpu 2000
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

from usv_model    import USVModel
from path_planner import build_mission_planner
from controllers  import PIDController, LQRController, MPPIController
from mppi_gpu     import MPPIControllerGPU, GPU_AVAILABLE

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DT          = 0.05
SPEED       = 0.5
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'mppi_gpu')

ISLANDS = [
    (-8,  -5,  6.0, 'SW Island'),
    ( 4,  10,  7.0, 'Central Island'),
    (15,  22,  5.5, 'NE Island'),
]

STYLE = {
    'PID':      {'color': '#E63946', 'lw': 1.8, 'ls': (0, (6, 2)),      'marker': 'o'},
    'iLQR':     {'color': '#457B9D', 'lw': 1.8, 'ls': (0, (4, 2, 1, 2)),'marker': 's'},
    'MPPI-CPU': {'color': '#F4A261', 'lw': 2.2, 'ls': (0, (3, 1)),       'marker': 'D'},
    'MPPI-GPU': {'color': '#2A9D8F', 'lw': 2.4, 'ls': 'solid',           'marker': '*'},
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
# Simulation runner  (identical contract to paper_comparison.py)
# ─────────────────────────────────────────────────────────────────────────────

def angle_wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _gpu_warmup(controller, traj, dt, n_calls=30):
    """
    Pre-compile all CUDA JIT kernels by running dummy steps before timing.
    CuPy compiles kernels on first call; without warmup those compilation
    delays (~100 ms each) inflate the reported per-step time.
    Only active for controllers that use CuPy (have use_gpu=True).
    """
    if not getattr(controller, 'use_gpu', False):
        return
    ref0, u0 = traj.at(0.0)
    state = np.array([ref0[0], ref0[1], ref0[2], u0 * 0.7, 0.0, 0.0])
    sig = controller.compute.__code__.co_varnames[
          :controller.compute.__code__.co_argcount]
    ref_eta, ref_u_d = traj.at(0.0)
    for k in range(n_calls):
        t_k = k * dt
        if 'ref_trajectory' in sig:
            controller.compute(state, traj, t_k, dt)
        else:
            controller.compute(state, ref_eta, ref_u_d, dt)
    controller.reset()   # reset warm nominal sequence before real run


def run_one(name, controller, usv, traj, dt=DT):
    """Closed-loop simulation for one controller. Returns metrics dict."""
    n_steps = len(traj.t) - 1
    logs = {k: np.zeros(n_steps + 1)
            for k in ['t', 'x', 'y', 'psi', 'u', 'v', 'r', 'cte', 'psi_e', 'u_e']}
    logs['tau'] = np.zeros((n_steps + 1, 3))

    ref0, u0 = traj.at(0.0)
    state = np.array([ref0[0], ref0[1], ref0[2], u0 * 0.7, 0.0, 0.0])
    controller.reset()

    # GPU warmup: force JIT compilation before the timed run
    _gpu_warmup(controller, traj, dt)

    step_times = []
    t_wall_start = time.time()

    for i in range(n_steps + 1):
        t = i * dt
        ref_eta, ref_u_d = traj.at(t)

        logs['t'][i]     = t
        logs['x'][i]     = state[0]
        logs['y'][i]     = state[1]
        logs['psi'][i]   = state[2]
        logs['u'][i]     = state[3]
        logs['v'][i]     = state[4]
        logs['r'][i]     = state[5]

        dx, dy = state[0] - ref_eta[0], state[1] - ref_eta[1]
        logs['cte'][i]   = np.hypot(dx, dy)
        logs['psi_e'][i] = angle_wrap(state[2] - ref_eta[2])
        logs['u_e'][i]   = state[3] - ref_u_d

        if i >= n_steps:
            break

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
        step_times.append(time.perf_counter() - t0c)

        logs['tau'][i] = tau
        state = usv.step(state, tau, t, dt)

        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            state[:3] = logs['x'][i], logs['y'][i], logs['psi'][i]
            state[3:] = 0.0

    wall = time.time() - t_wall_start
    logs['rmse']         = float(np.sqrt(np.mean(logs['cte'] ** 2)))
    logs['max_cte']      = float(logs['cte'].max())
    logs['mean_cte']     = float(logs['cte'].mean())
    logs['rmse_psi']     = float(np.sqrt(np.mean(logs['psi_e'] ** 2)))
    logs['ctrl_effort']  = float(np.mean(np.abs(logs['tau'][:, 0])))
    logs['comp_time_ms'] = float(np.mean(step_times) * 1000)
    logs['comp_std_ms']  = float(np.std(step_times) * 1000)
    logs['total_wall']   = wall

    dx = np.diff(logs['x']); dy = np.diff(logs['y'])
    logs['path_length']  = float(np.sum(np.hypot(dx, dy)))

    print(f"  [{name:>10}]  RMSE={logs['rmse']:.3f}m  "
          f"max={logs['max_cte']:.3f}m  "
          f"ctrl={logs['ctrl_effort']:.2f}N  "
          f"t_ctrl={logs['comp_time_ms']:.2f}±{logs['comp_std_ms']:.2f}ms  "
          f"wall={wall:.1f}s")
    return logs


# ─────────────────────────────────────────────────────────────────────────────
# Shared figure helpers
# ─────────────────────────────────────────────────────────────────────────────

def _island_patch(ax, x, y, r, alpha=0.25):
    ax.add_patch(Circle((x, y), r, color='#8B7355', alpha=alpha, zorder=1))
    ax.add_patch(Circle((x, y), r, color='#8B7355', fill=False,
                         lw=1.2, alpha=0.6, zorder=2))


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — XY trajectory
# ─────────────────────────────────────────────────────────────────────────────

def fig_trajectory(results, traj, save_path):
    fig, ax = plt.subplots(figsize=(10, 10))

    for x, y, r, label in ISLANDS:
        _island_patch(ax, x, y, r, alpha=0.30)
        ax.text(x, y, label, ha='center', va='center',
                fontsize=8, color='#5C4B2A', fontweight='bold', zorder=3)

    ax.plot(traj.x, traj.y, 'k--', lw=1.8, alpha=0.5,
            label='A* Reference Path', zorder=4)
    ax.plot(traj.x[0],  traj.y[0],  'g^', ms=14, zorder=10, label='Start (−25,−25)')
    ax.plot(traj.x[-1], traj.y[-1], 'r*', ms=16, zorder=10, label='Goal  ( 30, 30)')

    for name, log in results.items():
        s = STYLE[name]
        ax.plot(log['x'], log['y'],
                color=s['color'], lw=s['lw'], linestyle=s['ls'],
                label=f"{name}  (RMSE={log['rmse']:.3f} m)", zorder=5)

    ax.set_xlabel('x  (m)')
    ax.set_ylabel('y  (m)')
    ax.set_title('USV Bay Navigation — MPPI CPU vs GPU Trajectory Comparison',
                 fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.set_aspect('equal')
    ax.set_xlim(-32, 37); ax.set_ylim(-32, 37)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Tracking errors over time
# ─────────────────────────────────────────────────────────────────────────────

def fig_tracking_errors(results, save_path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    panels = [
        ('cte',   'Cross-Track Error (m)', 'Tracking Accuracy'),
        ('psi_e', 'Heading Error (rad)',    ''),
        ('u',     'Surge Speed (m/s)',      ''),
    ]

    for ax, (key, ylabel, title) in zip(axes, panels):
        for name, log in results.items():
            s = STYLE[name]
            ax.plot(log['t'], log[key], color=s['color'],
                    lw=s['lw'], linestyle=s['ls'], label=name)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title, fontweight='bold')
        if key == 'psi_e':
            ax.axhline(0, color='k', lw=0.8, ls='--')
        if key == 'cte':
            ax.legend(loc='upper right')

    axes[2].axhline(SPEED, color='k', lw=1.0, ls='--', alpha=0.6, label='Ref speed')
    axes[2].legend(loc='lower right')
    axes[-1].set_xlabel('Time (s)')
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Control inputs
# ─────────────────────────────────────────────────────────────────────────────

def fig_control_inputs(results, save_path):
    labels = ['Surge Force X (N)', 'Sway Force Y (N)', 'Yaw Moment N (N·m)']
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for j, (ax, ylabel) in enumerate(zip(axes, labels)):
        for name, log in results.items():
            s = STYLE[name]
            ax.plot(log['t'][:-1], log['tau'][:-1, j],
                    color=s['color'], lw=1.5, linestyle=s['ls'], label=name)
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


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Metrics bar chart  (same style as paper_comparison.py)
# ─────────────────────────────────────────────────────────────────────────────

def fig_metrics_table(results, save_path):
    names  = list(results.keys())
    colors = [STYLE[n]['color'] for n in names]
    metrics = {
        'RMSE (m)':         [results[n]['rmse']         for n in names],
        'Max CTE (m)':      [results[n]['max_cte']      for n in names],
        'Ctrl Effort (N)':  [results[n]['ctrl_effort']  for n in names],
        'Avg Compute (ms)': [results[n]['comp_time_ms'] for n in names],
    }

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, (title, vals) in zip(axes, metrics.items()):
        bars = ax.bar(names, vals, color=colors, edgecolor='k', linewidth=0.7)
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(title.split('(')[-1].rstrip(')') if '(' in title else '')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.03,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    fig.suptitle('Controller Performance Summary — Bay Navigation',
                 fontweight='bold', fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    print(f"  Saved: {save_path}")
    plt.close(fig)

    # LaTeX table
    print("\n  LaTeX Table:")
    print("  \\begin{tabular}{lcccc}")
    print("  Controller & RMSE (m) & Max CTE (m) & Ctrl Effort (N) & Compute (ms) \\\\")
    print("  \\hline")
    for n in names:
        r = results[n]
        print(f"  {n} & {r['rmse']:.3f} & {r['max_cte']:.3f} & "
              f"{r['ctrl_effort']:.2f} & {r['comp_time_ms']:.2f} \\\\")
    print("  \\end{tabular}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — GPU speedup focused chart
# ─────────────────────────────────────────────────────────────────────────────

def fig_compute_time(results, k_cpu, k_gpu, save_path):
    """
    Two-panel figure:
      Left  — per-step compute time (ms) with error bars (std)
      Right — RMSE vs compute time scatter (efficiency frontier)
    """
    names  = list(results.keys())
    colors = [STYLE[n]['color'] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # --- Left: bar chart of mean compute time ± std ---
    means = [results[n]['comp_time_ms'] for n in names]
    stds  = [results[n]['comp_std_ms']  for n in names]
    bars  = ax1.bar(names, means, yerr=stds, color=colors,
                    edgecolor='k', linewidth=0.7,
                    error_kw=dict(ecolor='#333333', capsize=5, lw=1.5))
    ax1.set_ylabel('Per-step compute time (ms)')
    ax1.set_title('Compute Time per Control Step\n(mean ± std over full run)',
                  fontweight='bold')
    for bar, val, std in zip(bars, means, stds):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + std + 0.05,
                 f'{val:.2f}ms', ha='center', va='bottom', fontsize=9)

    # Annotate sample counts for MPPI variants
    for name, bar in zip(names, bars):
        if 'MPPI-CPU' in name:
            ax1.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() / 2,
                     f'K={k_cpu}', ha='center', va='center',
                     fontsize=9, color='white', fontweight='bold')
        elif 'MPPI-GPU' in name:
            ax1.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() / 2,
                     f'K={k_gpu}', ha='center', va='center',
                     fontsize=9, color='white', fontweight='bold')

    # GPU speedup annotation
    if 'MPPI-CPU' in results and 'MPPI-GPU' in results:
        t_cpu = results['MPPI-CPU']['comp_time_ms']
        t_gpu = results['MPPI-GPU']['comp_time_ms']
        if t_gpu > 0:
            speedup = t_cpu / t_gpu
            ax1.annotate(
                f'GPU {speedup:.1f}× faster\n(with {k_gpu//k_cpu}× more samples)',
                xy=(names.index('MPPI-GPU'), t_gpu),
                xytext=(names.index('MPPI-GPU') + 0.55, t_gpu + max(means) * 0.15),
                fontsize=9, color='#2A9D8F',
                arrowprops=dict(arrowstyle='->', color='#2A9D8F', lw=1.5),
            )

    # --- Right: RMSE vs compute time scatter ---
    for name, s in STYLE.items():
        if name not in results:
            continue
        r = results[name]
        ax2.scatter(r['comp_time_ms'], r['rmse'],
                    color=s['color'], s=120, zorder=5,
                    marker=s['marker'], edgecolors='k', linewidths=0.6)
        ax2.annotate(name,
                     (r['comp_time_ms'], r['rmse']),
                     textcoords='offset points', xytext=(6, 4),
                     fontsize=9, color=s['color'])

    ax2.set_xlabel('Per-step compute time (ms)')
    ax2.set_ylabel('RMSE (m)')
    ax2.set_title('Quality vs Compute Cost\n(lower-left = better)',
                  fontweight='bold')

    fig.suptitle('MPPI: CPU vs GPU Performance Analysis', fontweight='bold', fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 — Combined dashboard
# ─────────────────────────────────────────────────────────────────────────────

def fig_dashboard(results, traj, k_cpu, k_gpu, save_path, gpu_actually_used=True):
    fig = plt.figure(figsize=(20, 13))
    gs  = GridSpec(3, 4, figure=fig, hspace=0.42, wspace=0.38)

    # (a) Trajectory — spans 2 rows × 1 col
    ax_traj = fig.add_subplot(gs[:2, 0])
    for x, y, r, label in ISLANDS:
        _island_patch(ax_traj, x, y, r, alpha=0.30)
        ax_traj.text(x, y + 0.5, label.split()[0], ha='center',
                     fontsize=7, color='#5C4B2A', fontweight='bold')
    ax_traj.plot(traj.x, traj.y, 'k--', lw=1.5, alpha=0.5, label='Reference')
    ax_traj.plot(traj.x[0],  traj.y[0],  'g^', ms=12, zorder=10)
    ax_traj.plot(traj.x[-1], traj.y[-1], 'r*', ms=14, zorder=10)
    for name, log in results.items():
        s = STYLE[name]
        ax_traj.plot(log['x'], log['y'], color=s['color'],
                     lw=s['lw'], linestyle=s['ls'], label=name)
    ax_traj.set_xlabel('x (m)'); ax_traj.set_ylabel('y (m)')
    ax_traj.set_title('(a) Trajectory Comparison', fontweight='bold')
    ax_traj.set_aspect('equal')
    ax_traj.legend(loc='upper left', fontsize=8)
    ax_traj.set_xlim(-32, 37); ax_traj.set_ylim(-32, 37)

    # (b) CTE
    ax_cte = fig.add_subplot(gs[0, 1])
    for name, log in results.items():
        s = STYLE[name]
        ax_cte.plot(log['t'], log['cte'], color=s['color'],
                    lw=1.8, linestyle=s['ls'])
    ax_cte.set_ylabel('CTE (m)'); ax_cte.set_title('(b) Cross-Track Error', fontweight='bold')
    ax_cte.legend([n for n in results], loc='upper right', fontsize=8)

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
    ax_u.axhline(SPEED, color='k', lw=1.0, ls='--', alpha=0.5)
    ax_u.set_ylabel('Surge u (m/s)')
    ax_u.set_title('(d) Surge Speed', fontweight='bold')

    # (e) Compute time bar
    ax_ct = fig.add_subplot(gs[1, 2])
    names  = list(results.keys())
    colors = [STYLE[n]['color'] for n in names]
    means  = [results[n]['comp_time_ms'] for n in names]
    stds   = [results[n]['comp_std_ms']  for n in names]
    ax_ct.bar(names, means, yerr=stds, color=colors, edgecolor='k',
              linewidth=0.7, error_kw=dict(ecolor='#333', capsize=4))
    ax_ct.set_ylabel('Compute (ms/step)')
    ax_ct.set_title('(e) Per-step Compute Time', fontweight='bold')
    ax_ct.set_xticklabels(names, rotation=15, ha='right')
    for bar, val in zip(ax_ct.patches, means):
        ax_ct.text(bar.get_x() + bar.get_width() / 2,
                   bar.get_height() * 1.04,
                   f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    # (f) RMSE vs compute scatter
    ax_sc = fig.add_subplot(gs[0, 3])
    for name in results:
        s = STYLE[name]
        r = results[name]
        ax_sc.scatter(r['comp_time_ms'], r['rmse'],
                      color=s['color'], s=100, marker=s['marker'],
                      edgecolors='k', lw=0.6, zorder=5)
        ax_sc.annotate(name, (r['comp_time_ms'], r['rmse']),
                       textcoords='offset points', xytext=(5, 3),
                       fontsize=8, color=s['color'])
    ax_sc.set_xlabel('Compute (ms)')
    ax_sc.set_ylabel('RMSE (m)')
    ax_sc.set_title('(f) Quality vs Cost', fontweight='bold')

    # (g) Summary bar — RMSE + Max CTE side by side
    ax_bar = fig.add_subplot(gs[1, 3])
    x_pos = np.arange(len(names))
    w = 0.38
    b1 = ax_bar.bar(x_pos - w/2, [results[n]['rmse']    for n in names],
                    w, label='RMSE', color=colors, edgecolor='k', lw=0.6, alpha=0.9)
    b2 = ax_bar.bar(x_pos + w/2, [results[n]['max_cte'] for n in names],
                    w, label='Max CTE', color=colors, edgecolor='k', lw=0.6, alpha=0.55,
                    hatch='//')
    ax_bar.set_xticks(x_pos); ax_bar.set_xticklabels(names, rotation=15, ha='right')
    ax_bar.set_ylabel('Error (m)')
    ax_bar.set_title('(g) RMSE & Max CTE', fontweight='bold')
    ax_bar.legend(fontsize=8)

    # (h) Bottom row — full metrics across all controllers
    ax_full = fig.add_subplot(gs[2, :])
    metric_sets = [
        ('RMSE (m)',      [results[n]['rmse']         for n in names], 0),
        ('Max CTE (m)',   [results[n]['max_cte']      for n in names], 1),
        ('Ctrl (N)',      [results[n]['ctrl_effort']  for n in names], 2),
        ('Compute (ms)',  [results[n]['comp_time_ms'] for n in names], 3),
    ]
    bar_c = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2']
    x_all = np.arange(len(names))
    width = 0.18
    for (label, vals, offset), bc in zip(metric_sets, bar_c):
        bars = ax_full.bar(x_all + offset * width, vals, width,
                           label=label, color=bc, edgecolor='k', lw=0.5)
        for bar, val in zip(bars, vals):
            ax_full.text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() * 1.02, f'{val:.2f}',
                         ha='center', va='bottom', fontsize=7, rotation=40)
    ax_full.set_xticks(x_all + 1.5 * width)
    ax_full.set_xticklabels(names, fontsize=11)
    ax_full.set_title('(h) Full Performance Metrics Summary', fontweight='bold')
    ax_full.legend(loc='upper right')
    ax_full.set_ylabel('Value')

    device_label = f'GPU (K={k_gpu})' if gpu_actually_used else f'CPU-fallback (K={k_gpu})'
    fig.suptitle(
        f'MPPI CPU (K={k_cpu}) vs {device_label} — Bay Navigation\n'
        f'Start (−25,−25) → Goal (30,30)  |  3 Islands  |  Wave/Wind/Current Disturbances',
        fontweight='bold', fontsize=12)

    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 — Animation
# ─────────────────────────────────────────────────────────────────────────────

def fig_animation(results, traj, save_path, fps=15, speed_factor=5):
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
    ax.set_title('MPPI CPU vs GPU — Bay Navigation Animation')

    names  = list(results.keys())
    trails = {n: ax.plot([], [], color=STYLE[n]['color'],
                         lw=STYLE[n]['lw'], linestyle=STYLE[n]['ls'],
                         label=n)[0] for n in names}
    dots   = {n: ax.plot([], [], STYLE[n]['marker'],
                         color=STYLE[n]['color'], ms=9, zorder=8)[0]
              for n in names}

    ax.legend(loc='upper left')
    time_text = ax.text(0.02, 0.96, '', transform=ax.transAxes,
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    n_total = max(len(results[n]['t']) for n in names)

    def update(frame):
        idx = min(frame * speed_factor, n_total - 1)
        for n in names:
            log = results[n]
            i   = min(idx, len(log['t']) - 1)
            trails[n].set_data(log['x'][:i+1], log['y'][:i+1])
            dots[n].set_data([log['x'][i]], [log['y'][i]])
        t_now = results[names[0]]['t'][min(idx, len(results[names[0]]['t'])-1)]
        time_text.set_text(f't = {t_now:.1f} s')
        return list(trails.values()) + list(dots.values()) + [time_text]

    n_frames = n_total // speed_factor
    ani = animation.FuncAnimation(fig, update, frames=n_frames,
                                  interval=1000 / fps, blit=False)

    mp4_path = save_path.replace('.gif', '.mp4')
    try:
        ani.save(mp4_path, writer=animation.FFMpegWriter(fps=fps, bitrate=1500))
        print(f"  Saved animation: {mp4_path}")
    except Exception:
        try:
            ani.save(save_path, writer='pillow', fps=fps)
            print(f"  Saved animation (GIF): {save_path}")
        except Exception as e:
            print(f"  Animation save failed: {e}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='MPPI CPU vs GPU comparison on bay navigation scenario')
    parser.add_argument('--k-cpu',    type=int,   default=600,
                        help='Sample count for MPPI-CPU (default: 600)')
    parser.add_argument('--k-gpu',    type=int,   default=2000,
                        help='Sample count for MPPI-GPU (default: 2000)')
    parser.add_argument('--horizon',  type=int,   default=25,
                        help='MPPI rollout horizon (default: 25)')
    parser.add_argument('--no-pid',   action='store_true', help='Skip PID')
    parser.add_argument('--no-ilqr',  action='store_true', help='Skip iLQR')
    parser.add_argument('--animate',  action='store_true', help='Save animation')
    parser.add_argument('--dt',       type=float, default=DT)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 70)
    print("  USV Bay Navigation — MPPI CPU vs GPU Controller Comparison")
    print(f"  GPU available: {GPU_AVAILABLE}")
    print(f"  MPPI-CPU: K={args.k_cpu}, horizon={args.horizon}")
    print(f"  MPPI-GPU: K={args.k_gpu}, horizon={args.horizon}")
    print("=" * 70)

    # ── Shared assets ────────────────────────────────────────────────────
    usv = USVModel()
    print(f"\n[1] Building A* trajectory (speed={SPEED} m/s) ...")
    _, traj, raw_wps = build_mission_planner(speed=SPEED, dt=args.dt)
    print(f"    Duration: {traj.t[-1]:.1f} s  |  Waypoints: {len(raw_wps)}")

    # ── Build controllers ────────────────────────────────────────────────
    print("\n[2] Initialising controllers ...")
    controllers = {}

    if not args.no_pid:
        controllers['PID'] = PIDController()
        print("    PID ready")

    if not args.no_ilqr:
        controllers['iLQR'] = LQRController(usv)
        print("    iLQR ready")

    print(f"    Building MPPI-CPU (K={args.k_cpu}) ...")
    mppi_cpu = MPPIController(usv, horizon=args.horizon, dt=args.dt,
                              K=args.k_cpu, lam=0.8)
    mppi_cpu.obstacles = [(x, y, r) for x, y, r, _ in ISLANDS]
    controllers['MPPI-CPU'] = mppi_cpu

    print(f"    Building MPPI-GPU (K={args.k_gpu}, GPU={GPU_AVAILABLE}) ...")
    mppi_gpu = MPPIControllerGPU(usv, horizon=args.horizon, dt=args.dt,
                                 K=args.k_gpu, lam=0.8)
    mppi_gpu.obstacles = [(x, y, r) for x, y, r, _ in ISLANDS]
    gpu_actually_used = mppi_gpu.use_gpu
    gpu_label = f'GPU K={args.k_gpu}' if gpu_actually_used else f'CPU-fallback K={args.k_gpu}'
    label_gpu = f'MPPI-GPU' if gpu_actually_used else 'MPPI-GPU*'
    controllers[label_gpu] = mppi_gpu
    # keep style entry consistent
    if label_gpu not in STYLE:
        STYLE[label_gpu] = STYLE['MPPI-GPU']

    # ── Run simulations ──────────────────────────────────────────────────
    print(f"\n[3] Running simulations (dt={args.dt} s) ...")
    results = {}
    for name, ctrl in controllers.items():
        print(f"  → {name} ...")
        results[name] = run_one(name, ctrl, usv, traj, dt=args.dt)

    # ── Console summary ──────────────────────────────────────────────────
    print(f"\n[4] Performance Summary")
    print(f"  {'Controller':<12} {'RMSE':>8} {'MaxCTE':>8} "
          f"{'MeanCTE':>9} {'Ctrl(N)':>9} {'ms/step':>10} {'std':>7}")
    print("  " + "-" * 68)
    for n, log in results.items():
        print(f"  {n:<12} {log['rmse']:>8.4f} {log['max_cte']:>8.4f} "
              f"{log['mean_cte']:>9.4f} {log['ctrl_effort']:>9.4f} "
              f"{log['comp_time_ms']:>10.3f} {log['comp_std_ms']:>7.3f}")

    gpu_key = label_gpu   # 'MPPI-GPU' or 'MPPI-GPU*'
    if 'MPPI-CPU' in results and gpu_key in results:
        t_cpu    = results['MPPI-CPU']['comp_time_ms']
        t_gpu_r  = results[gpu_key]['comp_time_ms']
        rmse_cpu = results['MPPI-CPU']['rmse']
        rmse_gpu = results[gpu_key]['rmse']
        device   = 'GPU' if gpu_actually_used else 'CPU-fallback'
        if t_gpu_r > 0:
            print(f"\n  {device} speedup vs CPU-MPPI:  {t_cpu/t_gpu_r:.2f}×  "
                  f"(CPU-K{args.k_cpu} {t_cpu:.2f}ms → {device}-K{args.k_gpu} {t_gpu_r:.2f}ms)")
        print(f"  RMSE gain:    CPU={rmse_cpu:.4f}m  {device}={rmse_gpu:.4f}m  "
              f"Δ={rmse_cpu-rmse_gpu:+.4f}m")

    # ── Save raw results ──────────────────────────────────────────────────
    np.save(os.path.join(RESULTS_DIR, 'results.npy'), results, allow_pickle=True)

    # ── Figures ───────────────────────────────────────────────────────────
    print(f"\n[5] Saving figures to: {RESULTS_DIR}/")

    fig_trajectory(results, traj,
                   os.path.join(RESULTS_DIR, '01_trajectories.png'))
    fig_tracking_errors(results,
                        os.path.join(RESULTS_DIR, '02_tracking_errors.png'))
    fig_control_inputs(results,
                       os.path.join(RESULTS_DIR, '03_control_inputs.png'))
    fig_metrics_table(results,
                      os.path.join(RESULTS_DIR, '04_metrics_bar.png'))
    fig_compute_time(results, args.k_cpu, args.k_gpu,
                     os.path.join(RESULTS_DIR, '05_compute_time.png'))
    fig_dashboard(results, traj, args.k_cpu, args.k_gpu,
                  os.path.join(RESULTS_DIR, '06_dashboard.png'),
                  gpu_actually_used=gpu_actually_used)

    if args.animate:
        print("  Generating animation ...")
        fig_animation(results, traj,
                      os.path.join(RESULTS_DIR, '07_animation.gif'))

    print(f"\n[Done] All results in: {os.path.abspath(RESULTS_DIR)}")


if __name__ == '__main__':
    main()
