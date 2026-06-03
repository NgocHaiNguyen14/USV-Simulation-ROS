"""
Publication-quality plotting and animation for USV simulation results.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend — switch to TkAgg for live display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch
import os

# Colour palette (colour-blind friendly)
COLOURS = {
    'PID':  '#E63946',
    'LQR':  '#457B9D',
    'MPC':  '#2A9D8F',
    'MPPI': '#E9C46A',
}
LINEWIDTHS = {'PID': 1.8, 'LQR': 1.8, 'MPC': 1.8, 'MPPI': 1.8}
DASHES = {'PID': (6,2), 'LQR': (4,2,1,2), 'MPC': (2,1), 'MPPI': (1,0)}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 130,
})


# -----------------------------------------------------------------------
def plot_trajectories(results, trajectory, save_path=None):
    """XY trajectory comparison of all controllers."""
    fig, ax = plt.subplots(figsize=(9, 7))

    # Reference
    ax.plot(trajectory.x, trajectory.y, 'k--', lw=2.2, label='Reference',
            zorder=10)
    ax.plot(trajectory.x[0], trajectory.y[0], 'ko', ms=9, zorder=11)
    ax.plot(trajectory.x[-1], trajectory.y[-1], 'ks', ms=9, zorder=11)

    for name, log in results.items():
        c = COLOURS.get(name, 'gray')
        lw = LINEWIDTHS.get(name, 1.5)
        ds = DASHES.get(name, (1, 0))
        ax.plot(log['x'], log['y'], color=c, lw=lw, dashes=ds,
                label=f"{name}  (RMSE={log['rmse']:.3f} m)", zorder=5)

    ax.set_xlabel('x  (m)')
    ax.set_ylabel('y  (m)')
    ax.set_title('USV Trajectory Tracking — XY Plane')
    ax.legend(loc='best')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    return fig


# -----------------------------------------------------------------------
def plot_errors(results, save_path=None):
    """Cross-track error over time for all controllers."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    ax0, ax1, ax2 = axes

    for name, log in results.items():
        c  = COLOURS.get(name, 'gray')
        lw = LINEWIDTHS.get(name, 1.5)
        ds = DASHES.get(name, (1, 0))
        ax0.plot(log['t'], log['cte'],     color=c, lw=lw, dashes=ds, label=name)
        ax1.plot(log['t'], np.degrees(log['psi_e']), color=c, lw=lw, dashes=ds)
        ax2.plot(log['t'], log['u'],       color=c, lw=lw, dashes=ds)

    ax0.set_ylabel('Cross-Track Error (m)')
    ax0.set_title('Tracking Performance Comparison')
    ax0.legend(loc='upper right')
    ax0.grid(True, alpha=0.3)

    ax1.set_ylabel('Heading Error (°)')
    ax1.axhline(0, color='k', lw=0.8, ls='--')
    ax1.grid(True, alpha=0.3)

    ax2.set_ylabel('Surge Speed (m/s)')
    ax2.set_xlabel('Time (s)')
    ax2.grid(True, alpha=0.3)

    # Reference speed line
    ref_names = list(results.keys())
    if ref_names:
        log0 = results[ref_names[0]]
        ax2.axhline(log0['u'].mean()*0 + 0.5, color='k', lw=1.0, ls='--', label='ref')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    return fig


# -----------------------------------------------------------------------
def plot_control_inputs(results, save_path=None):
    """Control forces and moment over time."""
    labels = ['Surge Force X (N)', 'Sway Force Y (N)', 'Yaw Moment N (N·m)']
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    for name, log in results.items():
        c  = COLOURS.get(name, 'gray')
        lw = LINEWIDTHS.get(name, 1.5)
        ds = DASHES.get(name, (1, 0))
        for j, ax in enumerate(axes):
            ax.plot(log['t'][:-1], log['tau'][:-1, j],
                    color=c, lw=lw, dashes=ds, label=name)

    for j, ax in enumerate(axes):
        ax.set_ylabel(labels[j])
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.set_title('Control Inputs Comparison')
            ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    return fig


# -----------------------------------------------------------------------
def plot_metrics_bar(results, save_path=None):
    """Bar chart summary: RMSE, max error, computation time."""
    names   = list(results.keys())
    rmse    = [results[n]['rmse']             for n in names]
    max_e   = [results[n]['max_error']        for n in names]
    comp_t  = [results[n]['computation_time'] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    bar_colours = [COLOURS.get(n, 'gray') for n in names]

    for ax, vals, title, unit in zip(
            axes,
            [rmse, max_e, comp_t],
            ['RMSE (m)', 'Max Error (m)', 'Computation Time (s)'],
            ['m', 'm', 's']):
        bars = ax.bar(names, vals, color=bar_colours, edgecolor='k', linewidth=0.7)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.02,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    fig.suptitle('Controller Performance Summary', fontweight='bold')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    return fig


# -----------------------------------------------------------------------
def plot_phase_portrait(results, save_path=None):
    """Surge-sway phase portrait for all controllers."""
    fig, ax = plt.subplots(figsize=(7, 6))

    for name, log in results.items():
        c  = COLOURS.get(name, 'gray')
        lw = LINEWIDTHS.get(name, 1.5)
        ds = DASHES.get(name, (1, 0))
        ax.plot(log['u'], log['v'], color=c, lw=lw, dashes=ds, label=name)

    ax.set_xlabel('Surge velocity u (m/s)')
    ax.set_ylabel('Sway velocity v (m/s)')
    ax.set_title('Phase Portrait: Surge–Sway')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    return fig


# -----------------------------------------------------------------------
def create_animation(results, trajectory, save_path=None,
                     fps=20, speed_factor=4):
    """
    Animated XY trajectory showing all controllers simultaneously.
    USV vessel drawn as a scaled arrow.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Limits
    all_x = np.concatenate([log['x'] for log in results.values()] + [trajectory.x])
    all_y = np.concatenate([log['y'] for log in results.values()] + [trajectory.y])
    margin = 2.0
    ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
    ax.set_ylim(all_y.min() - margin, all_y.max() + margin)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.25)
    ax.set_xlabel('x  (m)')
    ax.set_ylabel('y  (m)')
    ax.set_title('USV Trajectory Tracking Animation')

    # Reference path (static)
    ax.plot(trajectory.x, trajectory.y, 'k--', lw=1.5, alpha=0.5, label='Reference')
    ax.plot(trajectory.x[0],  trajectory.y[0],  'ko', ms=7)
    ax.plot(trajectory.x[-1], trajectory.y[-1], 'ks', ms=7)

    # Trajectory trails + vessel markers
    names = list(results.keys())
    trails  = {}
    vessels = {}
    texts   = {}

    for name in names:
        c = COLOURS.get(name, 'gray')
        trail_line, = ax.plot([], [], color=c, lw=1.6, alpha=0.8)
        trails[name] = trail_line
        # Vessel as directional arrow
        vessel = ax.annotate('', xy=(0, 0), xytext=(0, 0),
                             arrowprops=dict(arrowstyle='->', color=c,
                                            lw=2.5, mutation_scale=20))
        vessels[name] = vessel
        texts[name] = ax.text(0, 0, name, color=c, fontsize=8, ha='center')

    # Legend patches
    patches = [mpatches.Patch(color=COLOURS.get(n, 'gray'), label=n) for n in names]
    patches.append(mpatches.Patch(color='k', label='Reference'))
    ax.legend(handles=patches, loc='upper left', fontsize=9)

    time_text = ax.text(0.02, 0.96, '', transform=ax.transAxes,
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    n_frames_max = max(len(log['t']) for log in results.values())
    step = max(1, speed_factor)

    def init():
        for name in names:
            trails[name].set_data([], [])
        return list(trails.values())

    def update(frame):
        idx = frame * step
        for name in names:
            log = results[name]
            i = min(idx, len(log['t']) - 1)
            trails[name].set_data(log['x'][:i+1], log['y'][:i+1])

            # Vessel arrow
            x_v, y_v = log['x'][i], log['y'][i]
            psi_v = log['psi'][i]
            L = 0.8  # arrow length
            dx = L * np.cos(psi_v)
            dy = L * np.sin(psi_v)
            vessels[name].set_position((x_v + dx, y_v + dy))
            vessels[name].xy = (x_v + dx, y_v + dy)
            vessels[name].xytext = (x_v - dx*0.4, y_v - dy*0.4)
            texts[name].set_position((x_v + 0.5, y_v + 0.5))

        t_now = results[names[0]]['t'][min(idx, len(results[names[0]]['t'])-1)]
        time_text.set_text(f't = {t_now:.1f} s')
        return list(trails.values()) + [time_text]

    n_frames = n_frames_max // step
    ani = animation.FuncAnimation(fig, update, frames=n_frames,
                                  init_func=init, interval=1000/fps,
                                  blit=False)

    if save_path:
        writer = animation.FFMpegWriter(fps=fps, bitrate=1200)
        try:
            ani.save(save_path, writer=writer)
            print(f"  Saved animation: {save_path}")
        except Exception:
            # Fallback: pillow GIF
            gif_path = save_path.replace('.mp4', '.gif')
            try:
                ani.save(gif_path, writer='pillow', fps=fps)
                print(f"  Saved GIF animation: {gif_path}")
            except Exception as e:
                print(f"  Animation save failed: {e}. Skipping.")
    return ani, fig


# -----------------------------------------------------------------------
def plot_all(results, trajectory, out_dir='results'):
    """Save all publication figures."""
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n--- Saving figures to '{out_dir}/' ---")
    plot_trajectories(results, trajectory,  os.path.join(out_dir, 'trajectory_xy.png'))
    plot_errors(results,                    os.path.join(out_dir, 'tracking_errors.png'))
    plot_control_inputs(results,            os.path.join(out_dir, 'control_inputs.png'))
    plot_metrics_bar(results,               os.path.join(out_dir, 'metrics_bar.png'))
    plot_phase_portrait(results,            os.path.join(out_dir, 'phase_portrait.png'))
    print("--- All figures saved ---\n")
