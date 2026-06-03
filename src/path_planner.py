"""
A* Path Planner for USV Navigation with Obstacle Avoidance.

Obstacles: list of (x, y, radius) tuples — static islands + safety margin.
Returns a smooth Trajectory object from start to goal.
"""

import numpy as np
import heapq
from reference_trajectory import make_waypoints, Trajectory


class AStarPlanner:

    def __init__(self, x_min=-25, x_max=30, y_min=-25, y_max=30,
                 resolution=0.8, safety_margin=2.5):
        self.x_min = x_min; self.x_max = x_max
        self.y_min = y_min; self.y_max = y_max
        self.res   = resolution
        self.margin = safety_margin

        self.nx = int((x_max - x_min) / resolution) + 1
        self.ny = int((y_max - y_min) / resolution) + 1

        self.obstacles = []   # list of (x, y, radius)
        self.grid = None      # occupancy grid (True = blocked)

    def add_obstacle(self, x, y, radius):
        self.obstacles.append((x, y, radius))

    def build_grid(self):
        """Build binary occupancy grid with inflated obstacles."""
        self.grid = np.zeros((self.nx, self.ny), dtype=bool)
        xs = np.linspace(self.x_min, self.x_max, self.nx)
        ys = np.linspace(self.y_min, self.y_max, self.ny)
        XX, YY = np.meshgrid(xs, ys, indexing='ij')

        for ox, oy, r in self.obstacles:
            dist = np.sqrt((XX - ox)**2 + (YY - oy)**2)
            self.grid |= (dist < r + self.margin)

    def _to_idx(self, x, y):
        i = int(round((x - self.x_min) / self.res))
        j = int(round((y - self.y_min) / self.res))
        return (np.clip(i, 0, self.nx-1),
                np.clip(j, 0, self.ny-1))

    def _to_xy(self, i, j):
        return (self.x_min + i * self.res,
                self.y_min + j * self.res)

    def _heuristic(self, a, b):
        return np.hypot(a[0]-b[0], a[1]-b[1])

    def plan(self, start, goal):
        """
        A* search. Returns list of (x,y) waypoints or None if no path.
        start, goal: (x, y) tuples in world coordinates.
        """
        if self.grid is None:
            self.build_grid()

        si = self._to_idx(*start)
        gi = self._to_idx(*goal)

        # 8-connected grid
        moves = [(1,0),(0,1),(-1,0),(0,-1),
                 (1,1),(1,-1),(-1,1),(-1,-1)]

        open_set = []
        heapq.heappush(open_set, (0.0, si))

        came_from = {}
        g_cost = {si: 0.0}
        f_cost = {si: self._heuristic(si, gi)}

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == gi:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(self._to_xy(*current))
                    current = came_from[current]
                path.append(start)
                path.reverse()
                path[-1] = goal
                return path

            for dx, dy in moves:
                ni, nj = current[0]+dx, current[1]+dy
                if not (0 <= ni < self.nx and 0 <= nj < self.ny):
                    continue
                if self.grid[ni, nj]:
                    continue

                neighbor = (ni, nj)
                step = np.hypot(dx, dy) * self.res
                tentative_g = g_cost[current] + step

                if neighbor not in g_cost or tentative_g < g_cost[neighbor]:
                    came_from[neighbor] = current
                    g_cost[neighbor] = tentative_g
                    f = tentative_g + self._heuristic(neighbor, gi)
                    f_cost[neighbor] = f
                    heapq.heappush(open_set, (f, neighbor))

        return None   # no path found

    def smooth_path(self, waypoints, speed=0.5, dt=0.05, smooth_window=5):
        """
        Thin waypoints and smooth with a moving-average window,
        then return a Trajectory object.
        """
        if waypoints is None or len(waypoints) < 2:
            return None

        pts = np.array(waypoints)

        # --- Thin: keep every Nth point to reduce zig-zag ---
        thin = max(1, len(pts) // 80)
        pts = np.vstack([pts[::thin], pts[-1:]])

        # --- Smooth: moving-average on x and y ---
        w = smooth_window
        if len(pts) > 2*w:
            xs = np.convolve(pts[:,0], np.ones(w)/w, mode='valid')
            ys = np.convolve(pts[:,1], np.ones(w)/w, mode='valid')
            # Keep first and last exact
            xs = np.concatenate([[pts[0,0]], xs, [pts[-1,0]]])
            ys = np.concatenate([[pts[0,1]], ys, [pts[-1,1]]])
            pts = np.column_stack([xs, ys])

        return make_waypoints(pts.tolist(), speed=speed, dt=dt)

    def plan_and_smooth(self, start, goal, speed=0.5, dt=0.05):
        """One-call convenience: plan + smooth."""
        raw = self.plan(start, goal)
        if raw is None:
            print("[AStarPlanner] No path found! Check obstacles.")
            return None
        traj = self.smooth_path(raw, speed=speed, dt=dt)
        print(f"[AStarPlanner] Path found: {len(raw)} raw pts → "
              f"{len(traj.t)} traj pts, duration {traj.t[-1]:.1f}s")
        return traj, raw


def build_mission_planner(speed=0.5, dt=0.05):
    """
    Bay navigation mission:
      Start:  (-25, -25)  — open southern sea
      Goal:   ( 30,  30)  — northern bay exit
      Static obstacles: 13 islands forming a bay with narrow channels.
    Returns (planner, trajectory, raw_waypoints).
    """
    planner = AStarPlanner(x_min=-30, x_max=35,
                           y_min=-30, y_max=35,
                           resolution=0.8,
                           safety_margin=2.2)

    # --- 3 islands distributed across the bay ---
    planner.add_obstacle( -8,  -5,  6.0)   # island_southwest
    planner.add_obstacle(  4,  10,  7.0)   # island_centre
    planner.add_obstacle( 15,  22,  5.5)   # island_northeast

    START = (-25.0, -25.0)
    GOAL  = ( 30.0,  30.0)

    result = planner.plan_and_smooth(START, GOAL, speed=speed, dt=dt)
    if result is None:
        return planner, None, None
    traj, raw = result
    return planner, traj, raw


def build_slalom_mission(speed=0.5, dt=0.05):
    """
    Slalom mission — 5 islands creating a pronounced S-curve path.

    Island layout matches the reference image: two obstacles at offset
    lateral positions force the USV to make two distinct heading changes
    (first RIGHT past island B, then LEFT past island D), producing a
    clear S-curve from start to goal.

    Island A (-24,  4) r=7   large left anchor — closes off leftward escape
    Island B (-10,  0) r=5   medium centre     — blocks direct path, forces RIGHT turn
    Island C (-12, 20) r=3   small top         — visual context near goal
    Island D (  4, 12) r=6   medium upper-right— forces LEFT turn after gate 1
    Island E ( 14, -6) r=8   large lower-right — closes off eastward escape

    Gate 1 (first turn):  between B right-edge and E left-edge (~8 m gap)
    Gate 2 (second turn): left of D, right of A — path forced to sweep left

    Start : (-20, -22)
    Goal  : (  0,  26)
    """
    planner = AStarPlanner(x_min=-32, x_max=22,
                           y_min=-26, y_max=28,
                           resolution=0.8,
                           safety_margin=2.0)

    planner.add_obstacle(-24,   4, 7.0)   # Island A — large left anchor
    planner.add_obstacle(-10,   0, 5.0)   # Island B — medium centre
    planner.add_obstacle(-12,  20, 3.0)   # Island C — small top
    planner.add_obstacle(  4,  12, 6.0)   # Island D — medium upper-right
    planner.add_obstacle( 14,  -6, 8.0)   # Island E — large lower-right

    START = (-20.0, -22.0)
    GOAL  = (  0.0,  26.0)

    result = planner.plan_and_smooth(START, GOAL, speed=speed, dt=dt)
    if result is None:
        return planner, None, None
    traj, raw = result
    return planner, traj, raw


def build_triangle_mission(speed=0.5, dt=0.05):
    """
    Triangle mission:
      3 islands at triangle vertices (not collinear, far apart).
      Goal placed at the exact midpoint between Island B and Island C.

      Island A (SW vertex): (-18, -18), r=6m
      Island B (SE vertex): ( 22, -14), r=6m
      Island C (N  vertex): (  2,  24), r=6m

      Start : (-28, -28)
      Goal  : midpoint(B, C) = (12, 5)
    """
    planner = AStarPlanner(x_min=-32, x_max=30,
                           y_min=-32, y_max=30,
                           resolution=0.8,
                           safety_margin=2.5)

    planner.add_obstacle(-18, -18, 6.0)   # Island A — SW vertex
    planner.add_obstacle( 22, -14, 6.0)   # Island B — SE vertex
    planner.add_obstacle(  2,  24, 6.0)   # Island C — N  vertex

    START = (-28.0, -28.0)
    # Goal = exact midpoint of Island B and Island C centres
    GOAL  = ((22 + 2) / 2.0, (-14 + 24) / 2.0)   # = (12.0, 5.0)

    result = planner.plan_and_smooth(START, GOAL, speed=speed, dt=dt)
    if result is None:
        return planner, None, None
    traj, raw = result
    return planner, traj, raw
