#!/usr/bin/env python3
"""
Node: gazebo_usv_updater
Syncs the Python-simulated USV state into Gazebo for 3D visualization.

Our physics run in usv_state_publisher.py (full Fossen model).
This node reads /usv/odom and teleports the Gazebo model to match.

Subscribes:  /usv/odom  (nav_msgs/Odometry)
Uses service: /gazebo/set_model_state
"""

import rospy
import numpy as np
from nav_msgs.msg   import Odometry
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState
import tf.transformations as tft


class GazeboUSVUpdater:

    def __init__(self):
        rospy.init_node('gazebo_usv_updater', anonymous=False)

        self.model_name = rospy.get_param('~model_name', 'usv')

        # Wait for Gazebo service
        rospy.loginfo("Waiting for /gazebo/set_model_state ...")
        rospy.wait_for_service('/gazebo/set_model_state', timeout=20.0)
        self.set_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
        rospy.loginfo("Gazebo service ready — USV updater active")

        rospy.Subscriber('/usv/odom', Odometry, self._odom_cb, queue_size=5)

    def _odom_cb(self, msg):
        """Receive USV state and push to Gazebo model."""
        state = ModelState()
        state.model_name      = self.model_name
        state.reference_frame = 'world'

        # Position — place vessel slightly above water plane
        state.pose.position.x = msg.pose.pose.position.x
        state.pose.position.y = msg.pose.pose.position.y
        state.pose.position.z = 0.13   # half hull height above waterline

        state.pose.orientation = msg.pose.pose.orientation

        # Velocity
        state.twist.linear  = msg.twist.twist.linear
        state.twist.angular = msg.twist.twist.angular

        try:
            self.set_state(state)
        except rospy.ServiceException as e:
            rospy.logwarn_throttle(5.0, "set_model_state failed: %s", str(e))

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        node = GazeboUSVUpdater()
        node.run()
    except rospy.ROSInterruptException:
        pass
