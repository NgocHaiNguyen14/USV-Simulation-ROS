#!/usr/bin/env python3
"""
Node: comparison_publisher
Runs all 4 controllers in a Python simulation and publishes
their trajectories to separate ROS topics for simultaneous
RViz visualisation.

Publishes (one per algorithm):
  /compare/PID/path    (nav_msgs/Path)
  /compare/iLQR/path   (nav_msgs/Path)
  /compare/MPC/path    (nav_msgs/Path)
  /compare/MPPI/path   (nav_msgs/Path)
  /compare/reference   (nav_msgs/Path)
  /compare/metrics     (std_msgs/String) — JSON metrics

Also publishes island markers and the planned path.
"""

import rospy
import numpy as np
import sys, os, json, threading

from nav_msgs.msg         import Path
from geometry_msgs.msg    import PoseStamped, Quaternion
from std_msgs.msg         import String, ColorRGBA
from visualization_msgs.msg import MarkerArray, Marker
import tf.transformations as tft

sys.path.insert(0, '/home/sefas/Desktop/usv-mmms26/src')
from usv_model   import USVModel
from path_planner import build_mission_planner
from controllers  import (PIDController, LQRController,
                           MPCController, MPPIController)

ISLANDS = [
    (-8,  -5,  6.0, 'SW Island'),
    ( 4,  10,  7.0, 'Central Island'),
    (15,  22,  5.5, 'NE Island'),
]

# RViz colours per algorithm [r, g, b]
COLORS = {
    'PID':  (0.90, 0.22, 0.27),
    'iLQR': (0.27, 0.48, 0.62),
    'MPC':  (0.16, 0.61, 0.56),
    'MPPI': (0.91, 0.77, 0.41),
}

DT    = 0.05
SPEED = 0.5


def yaw_to_quat(yaw):
    q = tft.quaternion_from_euler(0, 0, float(yaw))
    return Quaternion(*q)


def angle_wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class ComparisonPublisher:

    def __init__(self):
        rospy.init_node('comparison_publisher', anonymous=False)

        skip_mpc  = rospy.get_param('~skip_mpc',  False)
        skip_mppi = rospy.get_param('~skip_mppi', False)

        rospy.loginfo("Comparison publisher starting ...")

        # ── Build shared assets ───────────────────────────────────────
        self.usv = USVModel()
        rospy.loginfo("Running A* path planner ...")
        _, self.traj, self.raw_wps = build_mission_planner(
            speed=SPEED, dt=DT)
        rospy.loginfo("Path ready: %.1f s", self.traj.t[-1])

        # ── Build controllers (failures are non-fatal) ────────────────
        self.controllers = {}

        try:
            self.controllers['PID'] = PIDController()
            rospy.loginfo("PID ready")
        except Exception as e:
            rospy.logwarn("PID failed: %s", e)

        try:
            self.controllers['iLQR'] = LQRController(self.usv)
            rospy.loginfo("iLQR ready")
        except Exception as e:
            rospy.logwarn("iLQR failed: %s", e)

        if not skip_mpc:
            try:
                rospy.loginfo("Building MPC (CasADi) ...")
                self.controllers['MPC'] = MPCController(self.usv, horizon=10, dt=0.1)
                rospy.loginfo("MPC ready")
            except Exception as e:
                rospy.logwarn("MPC skipped: %s", e)

        if not skip_mppi:
            try:
                rospy.loginfo("Building MPPI (K=600) ...")
                mppi = MPPIController(self.usv, horizon=25, dt=DT, K=600, lam=0.8)
                mppi.obstacles = [(x, y, r) for x, y, r, _ in ISLANDS]
                self.controllers['MPPI'] = mppi
                rospy.loginfo("MPPI ready")
            except Exception as e:
                rospy.logwarn("MPPI failed: %s", e)

        rospy.loginfo("Controllers ready: %s", list(self.controllers.keys()))

        # ── Publishers ────────────────────────────────────────────────
        self.pubs = {}
        for name in self.controllers:
            self.pubs[name] = rospy.Publisher(
                f'/compare/{name}/path', Path, queue_size=1, latch=True)

        self.pub_ref     = rospy.Publisher('/compare/reference',
                                           Path, queue_size=1, latch=True)
        self.pub_metrics = rospy.Publisher('/compare/metrics',
                                           String, queue_size=1, latch=True)
        self.pub_islands = rospy.Publisher('/compare/islands',
                                           MarkerArray, queue_size=1, latch=True)
        self.pub_wps     = rospy.Publisher('/compare/waypoints',
                                           MarkerArray, queue_size=1, latch=True)

        # ── Publish reference path immediately ───────────────────────
        self._pub_reference()
        self._pub_island_markers()
        self._pub_waypoints()

        # ── Run simulations in background ─────────────────────────────
        rospy.loginfo("Running all simulations (this may take a moment) ...")
        self.results = {}
        t = threading.Thread(target=self._run_all, daemon=True)
        t.start()

    # ------------------------------------------------------------------
    def _run_simulation(self, name, ctrl):
        """Run one closed-loop simulation and return trajectory log."""
        traj = self.traj
        n    = len(traj.t) - 1
        xs   = np.zeros(n+1); ys = np.zeros(n+1); psis = np.zeros(n+1)
        ctes = np.zeros(n+1)

        ref0, u0 = traj.at(0.0)
        state    = np.array([ref0[0], ref0[1], ref0[2], u0*0.7, 0.0, 0.0])
        ctrl.reset()

        for i in range(n+1):
            t = i * DT
            ref_eta, ref_u_d = traj.at(t)
            xs[i]   = state[0]; ys[i]   = state[1]; psis[i] = state[2]
            ctes[i] = np.hypot(state[0]-ref_eta[0], state[1]-ref_eta[1])
            if i >= n: break

            try:
                sig = ctrl.compute.__code__.co_varnames[
                      :ctrl.compute.__code__.co_argcount]
                tau = (ctrl.compute(state, traj, t, DT)
                       if 'ref_trajectory' in sig
                       else ctrl.compute(state, ref_eta, ref_u_d, DT))
            except Exception:
                tau = np.zeros(3)

            state = self.usv.step(state, tau, t, DT)
            if np.any(np.isnan(state)) or np.any(np.isinf(state)):
                state[:3] = xs[i], ys[i], psis[i]
                state[3:] = 0.0

        return xs, ys, psis, ctes

    def _run_all(self):
        metrics = {}
        for name, ctrl in self.controllers.items():
            rospy.loginfo("  Simulating %s ...", name)
            t0      = rospy.Time.now().to_sec()
            xs, ys, psis, ctes = self._run_simulation(name, ctrl)
            elapsed = rospy.Time.now().to_sec() - t0

            # Publish path
            path_msg = self._make_path(xs, ys, psis)
            self.pubs[name].publish(path_msg)
            rospy.loginfo("  %s done: RMSE=%.3f m  (%.1f s)",
                          name, np.sqrt(np.mean(ctes**2)), elapsed)

            metrics[name] = {
                'rmse':    float(np.sqrt(np.mean(ctes**2))),
                'max_cte': float(ctes.max()),
            }
            self.results[name] = (xs, ys)

        # Publish metrics JSON
        self.pub_metrics.publish(String(data=json.dumps(metrics, indent=2)))
        rospy.loginfo("All simulations complete.")

        # Pretty print
        rospy.loginfo("\n  Controller  |  RMSE (m)  |  Max CTE (m)")
        rospy.loginfo("  " + "-" * 38)
        for n, m in metrics.items():
            rospy.loginfo("  %-8s    |  %8.4f  |  %10.4f",
                          n, m['rmse'], m['max_cte'])

    # ------------------------------------------------------------------
    def _make_path(self, xs, ys, psis):
        msg = Path()
        msg.header.stamp    = rospy.Time.now()
        msg.header.frame_id = 'world'
        step = max(1, len(xs) // 500)   # downsample for RViz performance
        for i in range(0, len(xs), step):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x  = float(xs[i])
            ps.pose.position.y  = float(ys[i])
            ps.pose.position.z  = 0.08
            ps.pose.orientation = yaw_to_quat(psis[i])
            msg.poses.append(ps)
        return msg

    def _pub_reference(self):
        msg = Path()
        msg.header.stamp    = rospy.Time.now()
        msg.header.frame_id = 'world'
        step = max(1, len(self.traj.t) // 500)
        for i in range(0, len(self.traj.t), step):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x  = float(self.traj.x[i])
            ps.pose.position.y  = float(self.traj.y[i])
            ps.pose.position.z  = 0.06
            ps.pose.orientation = yaw_to_quat(self.traj.psi[i])
            msg.poses.append(ps)
        self.pub_ref.publish(msg)

    def _pub_island_markers(self):
        arr = MarkerArray()
        now = rospy.Time.now()
        for j, (ix, iy, ir, ilabel) in enumerate(ISLANDS):
            m = Marker()
            m.header.stamp = now; m.header.frame_id = 'world'
            m.ns = 'islands'; m.id = j
            m.type = Marker.CYLINDER; m.action = Marker.ADD
            m.pose.position.x = float(ix); m.pose.position.y = float(iy)
            m.pose.position.z = 0.0; m.pose.orientation.w = 1.0
            m.scale.x = ir*2; m.scale.y = ir*2; m.scale.z = 0.1
            m.color.r = 0.55; m.color.g = 0.46; m.color.b = 0.30; m.color.a = 0.35
            arr.markers.append(m)
            # Label
            t = Marker()
            t.header = m.header; t.ns = 'island_labels'; t.id = j+100
            t.type = Marker.TEXT_VIEW_FACING; t.action = Marker.ADD
            t.pose.position.x = float(ix); t.pose.position.y = float(iy)
            t.pose.position.z = ir + 0.5; t.pose.orientation.w = 1.0
            t.scale.z = 1.5; t.text = ilabel
            t.color.r = t.color.g = t.color.b = 1.0; t.color.a = 0.9
            arr.markers.append(t)
        self.pub_islands.publish(arr)

    def _pub_waypoints(self):
        arr = MarkerArray()
        now = rospy.Time.now()
        for j, (wx, wy) in enumerate(self.raw_wps):
            m = Marker()
            m.header.stamp = now; m.header.frame_id = 'world'
            m.ns = 'waypoints'; m.id = j
            m.type = Marker.SPHERE; m.action = Marker.ADD
            m.pose.position.x = float(wx); m.pose.position.y = float(wy)
            m.pose.position.z = 0.3; m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.5
            if j == 0:
                m.color.r=0.0; m.color.g=1.0; m.color.b=0.0; m.color.a=1.0
            elif j == len(self.raw_wps)-1:
                m.color.r=1.0; m.color.g=0.0; m.color.b=0.0; m.color.a=1.0
            else:
                m.color.r=0.0; m.color.g=0.85; m.color.b=0.85; m.color.a=0.7
            arr.markers.append(m)
        self.pub_wps.publish(arr)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        node = ComparisonPublisher()
        node.run()
    except rospy.ROSInterruptException:
        pass
