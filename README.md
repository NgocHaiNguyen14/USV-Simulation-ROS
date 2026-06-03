# USV Multi-Controller Trajectory Tracking Simulation

**Unmanned Surface Vehicle (USV) bay navigation with PID, iLQR, MPC, and MPPI controllers — pure-Python simulation + ROS Noetic / Gazebo 11 integration.**

---

## Demo Video — Triangle Mission (Gazebo + RViz)

> **Download or view:** [`result2-tri.mkv`](result2-tri.mkv) — full Gazebo simulation of the triangle mission with MPPI controller navigating around three islands.
>
> *(GitHub does not play `.mkv` inline — click the link above to download and play locally, or see `resultvid1.mp4` below for an inline preview.)*

https://github.com/user-attachments/assets/resultvid1.mp4

---

## Overview

This repository compares four trajectory-tracking controllers for a twin-propeller USV under realistic ocean disturbances (waves, wind, ocean current):

| Controller | Type | Compute |
|---|---|---|
| **PID** | Cascade LOS guidance | ~0.03 ms/step |
| **iLQR** | Linear–Quadratic Regulator (body-frame error) | ~0.03 ms/step |
| **MPC** | Nonlinear MPC — CasADi/IPOPT, N=12 | ~7 ms/step |
| **MPPI** | Sampling-based stochastic optimal control (Williams 2016) | ~5.5 ms/step |

Three navigation scenarios test the controllers in increasing difficulty:

| Scenario | World | Start → Goal | Obstacles |
|---|---|---|---|
| **Bay** | `ocean.world` | (−25,−25) → (30,30) | 3 islands + 2 patrol ships |
| **Triangle** | `ocean_triangle.world` | (−28,−28) → (12,5) | 3 islands at triangle vertices |
| **Slalom** | `ocean_slalom.world` | (−20,−22) → (0,26) | 5 islands forcing S-curve path |

The vehicle model follows **Fossen's 3-DOF equations of motion** (Cybership II parameters), integrated with RK4. All controllers are implemented in pure Python and shared between the standalone simulation and the ROS nodes.

---

## Repository Structure

```
usv-mmms26/
├── src/                            Python simulation core
│   ├── usv_model.py                Fossen 3-DOF dynamics (RK4, disturbances)
│   ├── controllers.py              PID, iLQR, MPC (CasADi), MPPI
│   ├── mppi_gpu.py                 GPU-accelerated MPPI (CuPy + single CUDA kernel)
│   ├── path_planner.py             A* path planner + bay / triangle / slalom missions
│   ├── reference_trajectory.py     Circle, lemniscate, straight-line, waypoint generators
│   ├── simulator.py                Closed-loop simulation runner
│   ├── plotting.py                 Publication-quality figures
│   ├── main.py                     Entry point — trajectory tracking comparison
│   ├── paper_comparison.py         Bay navigation paper figures (PID/iLQR/MPC/MPPI)
│   ├── mppi_gpu_comparison.py      MPPI CPU vs GPU — bay mission
│   ├── mppi_gpu_comparison_triangle.py   MPPI CPU vs GPU — triangle mission
│   └── mppi_gpu_comparison_slalom.py     MPPI CPU vs GPU — slalom mission
│
├── ros/                            ROS Noetic package (usv_sim)
│   ├── package.xml
│   ├── CMakeLists.txt
│   ├── launch/
│   │   ├── usv_full_sim.launch     Full stack: Gazebo + all nodes (bay)
│   │   ├── usv_triangle.launch     Triangle mission
│   │   ├── usv_slalom.launch       Slalom mission
│   │   ├── usv_comparison.launch   RViz-only: all 4 controllers simultaneously
│   │   └── usv_gazebo.launch       Gazebo + USV only (no controller)
│   ├── scripts/
│   │   ├── usv_state_publisher.py  Fossen physics node → /usv/odom
│   │   ├── usv_controller_node.py  Controller node → /usv/thrust
│   │   ├── trajectory_publisher.py A* path → /usv/reference + /usv/reference_path
│   │   ├── gazebo_usv_updater.py   Teleports Gazebo model to match Python physics
│   │   ├── obstacle_manager.py     Moves patrol ships, publishes /usv/ship_poses
│   │   └── comparison_publisher.py Runs all 4 controllers, publishes to RViz
│   ├── worlds/
│   │   ├── ocean.world             Bay mission (3 islands, Gerstner waves)
│   │   ├── ocean_triangle.world    Triangle mission
│   │   └── ocean_slalom.world      5-island slalom world
│   ├── urdf/
│   │   ├── usv_wamv.xacro          WAM-V twin-hull model (VRX meshes)
│   │   └── usv.xacro               Simplified box-hull model
│   └── rviz/
│       ├── usv_display.rviz        Live simulation display
│       └── comparison_display.rviz 4-controller comparison display
│
├── results/
│   ├── paper/                      Bay mission — PID/iLQR/MPC/MPPI figures
│   ├── mppi_gpu/                   MPPI CPU vs GPU — bay mission
│   ├── mppi_gpu_triangle/          MPPI CPU vs GPU — triangle mission
│   └── mppi_gpu_slalom/            MPPI CPU vs GPU — slalom mission
│
├── result2-tri.mkv                 Gazebo simulation video — triangle mission
└── resultvid1.mp4                  Gazebo simulation video — bay mission
```

---

## System Requirements

### Python-only simulation
- Python 3.8 or 3.10
- `numpy`, `matplotlib`, `scipy`
- `casadi` — for MPC: `pip install casadi`
- *(Optional)* `cupy-cuda12x` — for GPU-accelerated MPPI

### ROS + Gazebo simulation
- Ubuntu 20.04
- ROS Noetic
- Gazebo 11
- External ROS packages: `wave_gazebo`, `wamv_description` (from VRX)

---

## Installation

### 1 — Clone the repository
```bash
git clone https://github.com/<your-username>/usv-mmms26.git
cd usv-mmms26
```

### 2 — Install Python dependencies
```bash
pip install numpy matplotlib scipy casadi
# Optional GPU support (requires CUDA 12.x driver)
pip install "cupy-cuda12x[ctk]"
```

After installing CuPy, add the CUDA 12.x libraries to your library path (add to `~/.bashrc`):
```bash
_CUDA12="$HOME/.local/lib/python3.10/site-packages/nvidia"
export LD_LIBRARY_PATH="\
${_CUDA12}/nvjitlink/lib:${_CUDA12}/cuda_nvrtc/lib:\
${_CUDA12}/cublas/lib:${_CUDA12}/cuda_runtime/lib:\
${_CUDA12}/cufft/lib:${_CUDA12}/curand/lib:\
${_CUDA12}/cusolver/lib:${_CUDA12}/cusparse/lib:\
${LD_LIBRARY_PATH}"
```

### 3 — Set up the ROS workspace (Gazebo simulation only)
```bash
mkdir -p ~/ros_ws/src
cp -r ros ~/ros_ws/src/usv_sim
cd ~/ros_ws
catkin_make
source devel/setup.bash
```

---

## Usage

### Python-only simulation

**Bay navigation — all 4 controllers:**
```bash
cd src
python3 paper_comparison.py
# Figures saved to results/paper/
```

**MPPI CPU vs GPU comparison (bay / triangle / slalom):**
```bash
python3 mppi_gpu_comparison.py          --k-cpu 600 --k-gpu 2000
python3 mppi_gpu_comparison_triangle.py --k-cpu 600 --k-gpu 2000
python3 mppi_gpu_comparison_slalom.py   --k-cpu 600 --k-gpu 2000
```

**Trajectory tracking (lemniscate, circle, etc.):**
```bash
python3 main.py --traj lemniscate --controllers pid,lqr,mpc,mppi
python3 main.py --traj circle     --controllers pid,mppi --animate
```

### ROS + Gazebo simulation

```bash
# Bay mission (default: MPPI)
roslaunch usv_sim usv_full_sim.launch

# Choose algorithm
roslaunch usv_sim usv_full_sim.launch algorithm:=pid
roslaunch usv_sim usv_full_sim.launch algorithm:=lqr
roslaunch usv_sim usv_full_sim.launch algorithm:=mpc
roslaunch usv_sim usv_full_sim.launch algorithm:=mppi

# Triangle mission
roslaunch usv_sim usv_triangle.launch algorithm:=mppi

# Slalom mission
roslaunch usv_sim usv_slalom.launch algorithm:=mppi

# RViz-only — compare all 4 controllers simultaneously (no Gazebo)
roslaunch usv_sim usv_comparison.launch
roslaunch usv_sim usv_comparison.launch skip_mpc:=true   # skip slow MPC
```

---

## Results

### Bay Navigation — Controller Comparison

| Controller | RMSE (m) | Max CTE (m) | Ctrl Effort (N) | Compute (ms) |
|---|---|---|---|---|
| PID | 3.023 | 4.070 | 0.74 | 0.03 |
| iLQR | 0.302 | 0.691 | 0.60 | 0.03 |
| MPC | 0.323 | 1.062 | 0.92 | 7.01 |
| **MPPI** | **0.123** | **0.573** | 3.67 | 5.54 |

### MPPI CPU vs GPU (K=600 each, same sample count)

| Mission | MPPI-CPU (ms) | MPPI-GPU (ms) | Speedup |
|---|---|---|---|
| Bay | 5.55 | 2.32 | **2.39×** |
| Triangle | 5.52 | 2.27 | **2.43×** |
| Slalom | 6.03 | 2.34 | **2.57×** |

> GPU: NVIDIA GeForce RTX 3060. Speedup achieved via a single CUDA C kernel (CuPy `RawKernel`) that runs all K sample rollouts in one GPU launch, eliminating Python loop overhead.

### Figures

**Bay mission — trajectory comparison**

![Bay trajectories](results/paper/01_trajectories.png)

**Bay mission — tracking errors & control inputs**

![Tracking errors](results/paper/02_tracking_errors.png)

**MPPI CPU vs GPU — bay (K=600)**

![GPU compute time](results/mppi_gpu/05_compute_time.png)

**MPPI CPU vs GPU — slalom mission dashboard**

![Slalom dashboard](results/mppi_gpu_slalom/06_dashboard.png)

---

## Vehicle Model

The USV is modelled as a **3-DOF surface vessel** (Fossen, 2011) with twin propellers:

- **State:** `[x, y, ψ, u, v, r]` — position, heading, surge / sway / yaw-rate velocities
- **Control:** `[X, Y, N]` — surge force, sway force, yaw moment → split to port/starboard thrusters
- **Parameters:** Cybership II-inspired (m = 23.8 kg, Iz = 1.76 kg·m²)
- **Disturbances:** Ocean current (0.1 m/s), wind drag (0.5 m/s), first-order Gerstner waves
- **Integration:** RK4 at dt = 0.05 s

---

## ROS Architecture

```
trajectory_publisher  ──► /usv/reference ──────► usv_controller_node
        │                                                │
        └──► /usv/reference_path (RViz)      /usv/thrust │
                                                         ▼
obstacle_manager ──► /usv/ship_poses    usv_state_publisher (Fossen model)
        │                                        │
        └──► /usv/obstacles (RViz)        /usv/odom
                                                 │
                                     gazebo_usv_updater
                                                 │
                                         set_model_state
                                                 │
                                           Gazebo 3D
```

**Key design:** The Fossen physics runs entirely in `usv_state_publisher.py` (Python). Gazebo is **visual only** — the model is teleported each step to match the Python physics. This decouples control-quality physics from Gazebo's ODE solver.

---

## Acknowledgements

- Fossen, T.I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion Control.*
- Williams, G. et al. (2016). *Aggressive Driving with Model Predictive Path Integral Control.*
- VRX (Virtual RobotX) — WAM-V URDF and wave plugin: [github.com/osrf/vrx](https://github.com/osrf/vrx)
