#!/usr/bin/env python3
"""
Node: obstacle_manager
Moves dynamic ship obstacles in Gazebo and publishes their positions
for the controllers (MPPI/MPC obstacle avoidance cost).

Publishes:
  /usv/obstacles  (visualization_msgs/MarkerArray) — for RViz
  /usv/ship_poses (geometry_msgs/PoseArray)        — for controller cost function

Ships follow simple back-and-forth patrol routes across the map.
"""

import rospy
import numpy as np
from geometry_msgs.msg       import PoseArray, Pose
from visualization_msgs.msg  import MarkerArray, Marker
from gazebo_msgs.msg         import ModelState
from gazebo_msgs.srv         import SetModelState
import tf.transformations as tft


class Ship:
    """One dynamic obstacle ship following a linear patrol route."""
    def __init__(self, name, start, end, speed, radius=2.0):
        self.name   = name
        self.start  = np.array(start, dtype=float)
        self.end    = np.array(end,   dtype=float)
        self.speed  = speed
        self.radius = radius   # collision radius for controller cost

        self.pos    = self.start.copy()
        self.t      = 0.0

        seg = self.end - self.start
        self.length = np.linalg.norm(seg)
        self.dir    = seg / (self.length + 1e-9)
        self.yaw    = np.arctan2(self.dir[1], self.dir[0])

    def update(self, dt):
        self.t += self.speed * dt
        # Bounce back and forth
        frac = (self.t % (2 * self.length)) / self.length
        if frac <= 1.0:
            self.pos = self.start + frac * (self.end - self.start)
            self.yaw = np.arctan2(self.dir[1], self.dir[0])
        else:
            frac2 = frac - 1.0
            self.pos = self.end + frac2 * (self.start - self.end)
            self.yaw = np.arctan2(-self.dir[1], -self.dir[0])


class ObstacleManager:

    def __init__(self):
        rospy.init_node('obstacle_manager', anonymous=False)

        self.dt = rospy.get_param('~dt', 0.1)

        # --- Define patrol routes ---
        self.ships = [
            Ship('ship_1',
                 start=(-12,  2), end=(8, 10),
                 speed=0.4, radius=2.2),
            Ship('ship_2',
                 start=( 12, -8), end=(-6,  4),
                 speed=0.35, radius=2.0),
        ]

        # --- Gazebo model state service ---
        rospy.loginfo("Waiting for /gazebo/set_model_state ...")
        try:
            rospy.wait_for_service('/gazebo/set_model_state', timeout=15.0)
            self.set_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            self.gazebo_ok = True
        except Exception:
            rospy.logwarn("Gazebo service not available — ships won't move in 3D")
            self.gazebo_ok = False

        # --- Publishers ---
        self.pub_poses   = rospy.Publisher('/usv/ship_poses',
                                           PoseArray, queue_size=5)
        self.pub_markers = rospy.Publisher('/usv/obstacles',
                                           MarkerArray, queue_size=5)

        self.timer = rospy.Timer(rospy.Duration(self.dt), self._update)
        rospy.loginfo("Obstacle manager started — %d ships active", len(self.ships))

    # ------------------------------------------------------------------
    def _update(self, event):
        for ship in self.ships:
            ship.update(self.dt)
            if self.gazebo_ok:
                self._move_in_gazebo(ship)

        self._publish_poses()
        self._publish_markers()

    # ------------------------------------------------------------------
    def _move_in_gazebo(self, ship):
        state = ModelState()
        state.model_name      = ship.name
        state.reference_frame = 'world'
        state.pose.position.x = ship.pos[0]
        state.pose.position.y = ship.pos[1]
        state.pose.position.z = 0.15
        q = tft.quaternion_from_euler(0, 0, ship.yaw)
        state.pose.orientation.x = q[0]
        state.pose.orientation.y = q[1]
        state.pose.orientation.z = q[2]
        state.pose.orientation.w = q[3]
        state.twist.linear.x = ship.speed * np.cos(ship.yaw)
        state.twist.linear.y = ship.speed * np.sin(ship.yaw)
        try:
            self.set_state(state)
        except Exception:
            pass

    # ------------------------------------------------------------------
    def _publish_poses(self):
        msg = PoseArray()
        msg.header.stamp    = rospy.Time.now()
        msg.header.frame_id = 'world'
        for ship in self.ships:
            p = Pose()
            p.position.x = ship.pos[0]
            p.position.y = ship.pos[1]
            p.position.z = 0.15
            q = tft.quaternion_from_euler(0, 0, ship.yaw)
            p.orientation.x = q[0]; p.orientation.y = q[1]
            p.orientation.z = q[2]; p.orientation.w = q[3]
            msg.poses.append(p)
        self.pub_poses.publish(msg)

    # ------------------------------------------------------------------
    def _publish_markers(self):
        arr = MarkerArray()
        now = rospy.Time.now()

        for i, ship in enumerate(self.ships):
            # Ship body marker (box)
            m = Marker()
            m.header.stamp    = now
            m.header.frame_id = 'world'
            m.ns = 'ships'; m.id = i; m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = ship.pos[0]
            m.pose.position.y = ship.pos[1]
            m.pose.position.z = 0.20
            q = tft.quaternion_from_euler(0, 0, ship.yaw)
            m.pose.orientation.x = q[0]; m.pose.orientation.y = q[1]
            m.pose.orientation.z = q[2]; m.pose.orientation.w = q[3]
            m.scale.x = 2.0; m.scale.y = 0.7; m.scale.z = 0.4
            m.color.r = 1.0; m.color.g = 0.3; m.color.b = 0.0; m.color.a = 0.9
            arr.markers.append(m)

            # Safety radius ring
            r = Marker()
            r.header = m.header
            r.ns = 'ship_radius'; r.id = i + 100; r.type = Marker.CYLINDER
            r.action = Marker.ADD
            r.pose.position.x = ship.pos[0]
            r.pose.position.y = ship.pos[1]
            r.pose.position.z = 0.05
            r.pose.orientation.w = 1.0
            r.scale.x = ship.radius * 2; r.scale.y = ship.radius * 2; r.scale.z = 0.05
            r.color.r = 1.0; r.color.g = 0.0; r.color.b = 0.0; r.color.a = 0.25
            arr.markers.append(r)

        # Static island danger zones
        islands = [(2,3,5.0),(-4,8,4.0),(10,-2,3.5),(-2,-8,2.0),(14,12,2.5)]
        for j, (ix, iy, ir) in enumerate(islands):
            iz_m = Marker()
            iz_m.header.stamp    = now
            iz_m.header.frame_id = 'world'
            iz_m.ns = 'island_zones'; iz_m.id = j + 200
            iz_m.type = Marker.CYLINDER; iz_m.action = Marker.ADD
            iz_m.pose.position.x = ix
            iz_m.pose.position.y = iy
            iz_m.pose.position.z = 0.02
            iz_m.pose.orientation.w = 1.0
            iz_m.scale.x = (ir + 3.0)*2; iz_m.scale.y = (ir + 3.0)*2; iz_m.scale.z = 0.04
            iz_m.color.r = 1.0; iz_m.color.g = 0.5; iz_m.color.b = 0.0; iz_m.color.a = 0.18
            arr.markers.append(iz_m)

        self.pub_markers.publish(arr)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        node = ObstacleManager()
        node.run()
    except rospy.ROSInterruptException:
        pass
