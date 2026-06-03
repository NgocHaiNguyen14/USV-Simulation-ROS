#!/usr/bin/env python3
"""
Node: usv_state_publisher
Publishes USV simulated state (position, velocity) to ROS topics.

Topics published:
  /usv/odom  (nav_msgs/Odometry) — full pose + velocity
  /usv/pose  (geometry_msgs/PoseStamped) — position + heading only

This node runs the USV physics internally and publishes at 20 Hz.
It is the "plant model" in the control loop.
"""

import rospy
import numpy as np
import sys
import os

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, Quaternion, TransformStamped
from std_msgs.msg import Float64MultiArray
import tf2_ros
import tf.transformations as tft

# Load USV model from our simulation package
sys.path.insert(0, '/home/sefas/Desktop/usv-mmms26/src')
try:
    from usv_model import USVModel
    MODEL_LOADED = True
except ImportError:
    MODEL_LOADED = False
    rospy.logwarn("usv_model not found — using built-in simple model")


class SimpleUSVModel:
    """Fallback simple 3DOF kinematic model if usv_model.py not available."""
    def __init__(self):
        self.m  = 23.8
        self.Iz = 1.76

    def step(self, state, tau, t, dt):
        x, y, psi, u, v, r = state
        c, s = np.cos(psi), np.sin(psi)
        # Simplified Euler dynamics
        u_dot = (tau[0] - 0.72*u) / self.m
        v_dot = (tau[1] - 0.88*v) / self.m
        r_dot = (tau[2] - 1.9 *r) / self.Iz
        return np.array([
            x + dt*(c*u - s*v),
            y + dt*(s*u + c*v),
            psi + dt*r,
            u + dt*u_dot,
            v + dt*v_dot,
            r + dt*r_dot
        ])


class USVStatePublisher:

    def __init__(self):
        rospy.init_node('usv_state_publisher', anonymous=False)

        # --- Parameters (set from launch file or command line) ---
        self.dt    = rospy.get_param('~dt',       0.05)   # simulation timestep
        self.frame = rospy.get_param('~frame_id', 'world')

        # --- Physics model ---
        self.model = USVModel() if MODEL_LOADED else SimpleUSVModel()
        # Initial state depends on mission
        mission = rospy.get_param('~mission', 'bay')
        if mission == 'triangle':
            self.state = np.array([-28.0, -28.0, np.pi/4, 0.35, 0.0, 0.0])
        else:
            self.state = np.array([-25.0, -25.0, np.pi/4, 0.35, 0.0, 0.0])
        self.tau   = np.array([0.0, 0.0, 0.0])  # current control input
        self.t     = 0.0

        # --- Publishers ---
        self.pub_odom = rospy.Publisher('/usv/odom',  Odometry,      queue_size=10)
        self.pub_pose = rospy.Publisher('/usv/pose',  PoseStamped,   queue_size=10)

        # --- Subscriber: receive thrust commands from controller ---
        rospy.Subscriber('/usv/thrust', Float64MultiArray, self.thrust_callback)

        # --- TF broadcaster (for RViz coordinate frames) ---
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        # --- Timer: runs at 1/dt Hz ---
        self.timer = rospy.Timer(rospy.Duration(self.dt), self.update)

        rospy.loginfo("USV State Publisher started | dt=%.3f s | model=%s",
                      self.dt, type(self.model).__name__)

    # ------------------------------------------------------------------
    def thrust_callback(self, msg):
        """Receive [X, Y, N] thrust command from controller node."""
        if len(msg.data) >= 3:
            self.tau = np.array(msg.data[:3])

    # ------------------------------------------------------------------
    def update(self, event):
        """Integrate physics one step and publish state."""
        # Clamp tau before stepping to prevent instability
        tau_safe = np.clip(self.tau, -25.0, 25.0)

        new_state = self.model.step(self.state, tau_safe, self.t, self.dt)

        # Guard against NaN / Inf — reset to last good state if it occurs
        if np.any(np.isnan(new_state)) or np.any(np.isinf(new_state)):
            rospy.logwarn_throttle(2.0, "NaN/Inf detected in USV state — resetting velocities")
            new_state = self.state.copy()
            new_state[3:] = 0.0   # zero velocities, keep position
        else:
            # Clamp velocities to physically reasonable bounds
            new_state[3] = np.clip(new_state[3], -3.0, 3.0)   # surge
            new_state[4] = np.clip(new_state[4], -2.0, 2.0)   # sway
            new_state[5] = np.clip(new_state[5], -1.5, 1.5)   # yaw rate

        self.state = new_state
        self.t    += self.dt

        x, y, psi, u, v, r = self.state
        now = rospy.Time.now()

        # --- Odometry message ---
        odom = Odometry()
        odom.header.stamp    = now
        odom.header.frame_id = self.frame
        odom.child_frame_id  = 'base_link'

        # Position
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = 0.0

        # Heading → quaternion (rotation around Z axis)
        q = tft.quaternion_from_euler(0.0, 0.0, psi)
        odom.pose.pose.orientation = Quaternion(*q)

        # Velocity (body frame)
        odom.twist.twist.linear.x  = u
        odom.twist.twist.linear.y  = v
        odom.twist.twist.angular.z = r

        self.pub_odom.publish(odom)

        # --- PoseStamped message (simpler, for RViz path display) ---
        pose = PoseStamped()
        pose.header.stamp    = now
        pose.header.frame_id = self.frame
        pose.pose = odom.pose.pose
        self.pub_pose.publish(pose)

        # --- TF transform: world → base_link ---
        tf_msg = TransformStamped()
        tf_msg.header.stamp    = now
        tf_msg.header.frame_id = self.frame
        tf_msg.child_frame_id  = 'base_link'
        tf_msg.transform.translation.x = x
        tf_msg.transform.translation.y = y
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation = Quaternion(*q)
        self.tf_broadcaster.sendTransform(tf_msg)

    # ------------------------------------------------------------------
    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        node = USVStatePublisher()
        node.run()
    except rospy.ROSInterruptException:
        pass
