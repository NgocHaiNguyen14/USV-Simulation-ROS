#!/usr/bin/env python3
"""
Node: trajectory_publisher
Runs A* path planning from START to GOAL, then publishes the
reference trajectory for USV controllers and RViz visualization.

Publishes:
  /usv/reference        (geometry_msgs/PoseStamped)  — current ref point
  /usv/reference_path   (nav_msgs/Path)               — full planned path
  /usv/actual_path      (nav_msgs/Path)               — recorded actual path
  /usv/waypoints        (visualization_msgs/MarkerArray) — A* waypoints

Subscribes:
  /usv/odom             (nav_msgs/Odometry)           — record actual path
"""

import rospy
import numpy as np
import sys, os

from nav_msgs.msg             import Odometry, Path
from geometry_msgs.msg        import PoseStamped, Quaternion
from visualization_msgs.msg   import MarkerArray, Marker
import tf.transformations as tft

sys.path.insert(0, '/home/sefas/Desktop/usv-mmms26/src')
from path_planner import build_mission_planner, build_triangle_mission


def yaw_to_quat(yaw):
    q = tft.quaternion_from_euler(0, 0, yaw)
    return Quaternion(*q)


class TrajectoryPublisher:

    def __init__(self):
        rospy.init_node('trajectory_publisher', anonymous=False)

        speed   = rospy.get_param('~speed',   0.5)
        self.dt = rospy.get_param('~dt',      0.05)
        mission = rospy.get_param('~mission', 'bay')

        rospy.loginfo("Running A* path planner (mission=%s)...", mission)
        if mission == 'triangle':
            self.planner, self.traj, self.raw_wps = \
                build_triangle_mission(speed=speed, dt=self.dt)
        else:
            self.planner, self.traj, self.raw_wps = \
                build_mission_planner(speed=speed, dt=self.dt)

        if self.traj is None:
            rospy.logerr("A* failed to find a path! Check obstacle positions.")
            rospy.signal_shutdown("No path found")
            return

        self.t0 = None

        # --- Publishers ---
        self.pub_ref  = rospy.Publisher('/usv/reference',
                                        PoseStamped,  queue_size=5)
        self.pub_path = rospy.Publisher('/usv/reference_path',
                                        Path, queue_size=1, latch=True)
        self.pub_act  = rospy.Publisher('/usv/actual_path',
                                        Path, queue_size=10)
        self.pub_wps  = rospy.Publisher('/usv/waypoints',
                                        MarkerArray, queue_size=1, latch=True)

        rospy.set_param('/usv/ref_speed', speed)
        rospy.set_param('/usv/start_x',  float(self.raw_wps[0][0]))
        rospy.set_param('/usv/start_y',  float(self.raw_wps[0][1]))

        # Record actual path
        self.actual_path = Path()
        self.actual_path.header.frame_id = 'world'
        rospy.Subscriber('/usv/odom', Odometry, self._odom_cb, queue_size=5)

        # Publish static reference path and waypoints once
        self._publish_full_path()
        self._publish_waypoint_markers()

        self.timer = rospy.Timer(rospy.Duration(self.dt), self._publish_ref)

        rospy.loginfo("Trajectory ready — %.1f s, %d waypoints",
                      self.traj.t[-1], len(self.raw_wps))
        rospy.loginfo("START: (%.1f, %.1f) → GOAL: (%.1f, %.1f)",
                      self.raw_wps[0][0],  self.raw_wps[0][1],
                      self.raw_wps[-1][0], self.raw_wps[-1][1])

    # ------------------------------------------------------------------
    def _publish_full_path(self):
        path_msg = Path()
        path_msg.header.frame_id = 'world'
        path_msg.header.stamp    = rospy.Time.now()
        for i in range(len(self.traj.t)):
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x  = self.traj.x[i]
            ps.pose.position.y  = self.traj.y[i]
            ps.pose.position.z  = 0.06
            ps.pose.orientation = yaw_to_quat(self.traj.psi[i])
            path_msg.poses.append(ps)
        self.pub_path.publish(path_msg)
        rospy.loginfo("Reference path published (%d pts)", len(path_msg.poses))

    # ------------------------------------------------------------------
    def _publish_waypoint_markers(self):
        arr = MarkerArray()
        for i, (wx, wy) in enumerate(self.raw_wps):
            m = Marker()
            m.header.stamp    = rospy.Time.now()
            m.header.frame_id = 'world'
            m.ns = 'waypoints'; m.id = i
            m.type = Marker.SPHERE; m.action = Marker.ADD
            m.pose.position.x = wx
            m.pose.position.y = wy
            m.pose.position.z = 0.3
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.4
            # Colour: green start, red end, cyan intermediate
            if i == 0:
                m.color.r=0.0; m.color.g=1.0; m.color.b=0.0; m.color.a=1.0
            elif i == len(self.raw_wps)-1:
                m.color.r=1.0; m.color.g=0.0; m.color.b=0.0; m.color.a=1.0
            else:
                m.color.r=0.0; m.color.g=0.85; m.color.b=0.85; m.color.a=0.8
            arr.markers.append(m)
        self.pub_wps.publish(arr)

    # ------------------------------------------------------------------
    def _publish_ref(self, event):
        if self.t0 is None:
            self.t0 = rospy.Time.now().to_sec()

        t_sim = rospy.Time.now().to_sec() - self.t0

        if t_sim > self.traj.t[-1]:
            t_sim = self.traj.t[-1]   # hold at goal

        ref_eta, _ = self.traj.at(t_sim)
        xd, yd, psid = ref_eta

        msg = PoseStamped()
        msg.header.stamp    = rospy.Time.now()
        msg.header.frame_id = 'world'
        msg.pose.position.x  = xd
        msg.pose.position.y  = yd
        msg.pose.position.z  = 0.06
        msg.pose.orientation = yaw_to_quat(psid)
        self.pub_ref.publish(msg)

    # ------------------------------------------------------------------
    def _odom_cb(self, msg):
        ps = PoseStamped()
        ps.header              = msg.header
        ps.header.frame_id     = 'world'
        ps.pose                = msg.pose.pose
        ps.pose.position.z     = 0.06

        self.actual_path.header.stamp = msg.header.stamp
        self.actual_path.poses.append(ps)
        if len(self.actual_path.poses) > 4000:
            self.actual_path.poses = self.actual_path.poses[-4000:]
        self.pub_act.publish(self.actual_path)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        node = TrajectoryPublisher()
        node.run()
    except rospy.ROSInterruptException:
        pass
