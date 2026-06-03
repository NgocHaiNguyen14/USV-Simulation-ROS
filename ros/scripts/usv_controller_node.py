#!/usr/bin/env python3
"""
Node: usv_controller_node
Closed-loop trajectory tracking controller for USV.

Subscribes:
  /usv/odom          (nav_msgs/Odometry)
  /usv/reference     (geometry_msgs/PoseStamped)
  /usv/ship_poses    (geometry_msgs/PoseArray)   — dynamic obstacles for MPPI

Publishes:
  /usv/thrust        (std_msgs/Float64MultiArray) — [X, Y, N]

Parameter ~algorithm:  pid | lqr | mpc | mppi
"""

import rospy
import numpy as np
import sys, os, threading

from nav_msgs.msg        import Odometry
from geometry_msgs.msg   import PoseStamped, PoseArray
from std_msgs.msg        import Float64MultiArray, String
import tf.transformations as tft

sys.path.insert(0, '/home/sefas/Desktop/usv-mmms26/src')
from usv_model            import USVModel
from controllers          import PIDController, LQRController, MPCController, MPPIController
from path_planner         import build_mission_planner, build_triangle_mission

# Static obstacles (bay islands) — must match path_planner.py exactly
STATIC_OBSTACLES = [
    ( -8,  -5,  6.0),   # island_southwest
    (  4,  10,  7.0),   # island_centre
    ( 15,  22,  5.5),   # island_northeast
]


def quat_to_yaw(q):
    return tft.euler_from_quaternion([q.x, q.y, q.z, q.w])[2]


def angle_wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class ControllerNode:

    def __init__(self):
        rospy.init_node('usv_controller_node', anonymous=False)

        self.algorithm = rospy.get_param('~algorithm', 'mppi').lower()
        self.dt        = rospy.get_param('~dt',        0.05)
        mission        = rospy.get_param('~mission',   'bay')

        rospy.loginfo("Controller | algorithm=%s | mission=%s | dt=%.3f",
                      self.algorithm, mission, self.dt)

        self.usv = USVModel()

        # Build planned trajectory matching the active mission
        if mission == 'triangle':
            _, self.traj, _ = build_triangle_mission(speed=0.5, dt=self.dt)
        else:
            _, self.traj, _ = build_mission_planner(speed=0.5, dt=self.dt)

        self.ctrl = self._build_controller(self.algorithm)

        if mission == 'triangle':
            self.state = np.array([-28.0, -28.0, np.pi/4, 0.35, 0.0, 0.0])
        else:
            self.state = np.array([-25.0, -25.0, np.pi/4, 0.35, 0.0, 0.0])
        self.state_ok  = False
        self.ref_eta   = np.array([-20.0, -20.0, np.pi/4])
        self.ref_u_d   = 0.5
        self.t_start   = None
        self._lock     = threading.Lock()

        self.dynamic_obstacles = []   # list of (x,y,r) from ship_poses

        rospy.Subscriber('/usv/odom',       Odometry,    self._odom_cb,  queue_size=5)
        rospy.Subscriber('/usv/reference',  PoseStamped, self._ref_cb,   queue_size=5)
        rospy.Subscriber('/usv/ship_poses', PoseArray,   self._ships_cb, queue_size=5)

        self.pub_thrust   = rospy.Publisher('/usv/thrust',
                                            Float64MultiArray, queue_size=10)
        self.pub_alg_name = rospy.Publisher('/usv/active_algorithm',
                                            String, queue_size=1, latch=True)
        self.pub_alg_name.publish(String(data=self.algorithm.upper()))

        self.timer = rospy.Timer(rospy.Duration(self.dt), self._control_loop)
        rospy.loginfo("Controller ready: %s", self.algorithm.upper())

    # ------------------------------------------------------------------
    def _build_controller(self, name):
        if name == 'pid':
            return PIDController()
        elif name in ('lqr', 'ilqr'):
            return LQRController(self.usv)
        elif name == 'mpc':
            rospy.loginfo("Building MPC (horizon=12)")
            return MPCController(self.usv, horizon=12, dt=0.1)
        elif name == 'mppi':
            rospy.loginfo("Building MPPI (K=600, horizon=25)")
            ctrl = MPPIController(self.usv, horizon=25, dt=self.dt, K=600, lam=0.8)
            # Use correct obstacle set for active mission
            if rospy.get_param('~mission', 'bay') == 'triangle':
                ctrl.obstacles = [(-18,-18,6.0),(22,-14,6.0),(2,24,6.0)]
            else:
                ctrl.obstacles = list(STATIC_OBSTACLES)
            return ctrl
        else:
            rospy.logwarn("Unknown algorithm '%s', using PID", name)
            return PIDController()

    # ------------------------------------------------------------------
    def _odom_cb(self, msg):
        with self._lock:
            p, q, t = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
            self.state = np.array([p.x, p.y, quat_to_yaw(q),
                                   t.linear.x, t.linear.y, t.angular.z])
            self.state_ok = True
            if self.t_start is None:
                self.t_start = rospy.Time.now().to_sec()

    def _ref_cb(self, msg):
        with self._lock:
            p, q = msg.pose.position, msg.pose.orientation
            self.ref_eta = np.array([p.x, p.y, quat_to_yaw(q)])
            self.ref_u_d = rospy.get_param('/usv/ref_speed', 0.5)

    def _ships_cb(self, msg):
        """Update dynamic obstacle list for MPPI."""
        ships = []
        for pose in msg.poses:
            ships.append((pose.position.x, pose.position.y, 2.5))
        self.dynamic_obstacles = ships
        if self.algorithm == 'mppi':
            self.ctrl.obstacles = list(STATIC_OBSTACLES) + ships

    # ------------------------------------------------------------------
    def _control_loop(self, event):
        with self._lock:
            if not self.state_ok:
                return
            state   = self.state.copy()
            ref_eta = self.ref_eta.copy()
            ref_u_d = self.ref_u_d
            t_start = self.t_start
            traj    = self.traj

        t_now = rospy.Time.now().to_sec()
        t_sim = (t_now - t_start) if t_start else 0.0

        try:
            if self.algorithm in ('mpc', 'mppi') and traj is not None:
                tau = self.ctrl.compute(state, traj, t_sim, self.dt)
            else:
                tau = self.ctrl.compute(state, ref_eta, ref_u_d, self.dt)
        except Exception as e:
            rospy.logwarn_throttle(5.0, "Controller error: %s", str(e))
            tau = np.zeros(3)

        msg = Float64MultiArray()
        msg.data = [float(tau[0]), float(tau[1]), float(tau[2])]
        self.pub_thrust.publish(msg)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        node = ControllerNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
