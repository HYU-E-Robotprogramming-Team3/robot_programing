#!/usr/bin/env python3
"""Show the detected ArUco marker in Gazebo Classic as a textured plate.

Subscribes: /marker_display/markers (MarkerArray from marker_display.py, base_link frame)
  id 1 (CUBE)  : marker position
  id 3 (ARROW) : marker normal, used for the plate yaw
Moves the 'detected_aruco' model (world file) through /aruco_visualization/set_entity_state.
Hides the plate (z = -2) when the marker has not been seen for hide_after seconds.
"""
import math
import time

import rclpy
from gazebo_msgs.srv import SetEntityState
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


class ArucoDisplay(Node):
    def __init__(self):
        super().__init__('gazebo_aruco_display')
        self.robot_base = self.declare_parameter('robot_base', 'twolinkbotO::base_link').value
        self.hide_after = self.declare_parameter('hide_after', 0.5).value
        self.client = self.create_client(SetEntityState, '/aruco_visualization/set_entity_state')
        self.create_subscription(MarkerArray, '/marker_display/markers', self.on_markers, 10)
        self.create_timer(0.1, self.update_display)
        self.position = None
        self.yaw = 0.0
        self.last_detection = 0.0
        self.visible = False
        self.pending = None
        self.get_logger().info(
            f'Gazebo ArUco display started: /marker_display/markers -> {self.robot_base}')

    def on_markers(self, message):
        for marker in message.markers:
            if marker.ns != 'marker_display' or marker.action != Marker.ADD:
                continue
            if marker.id == 1:
                point = marker.pose.position
                if all(math.isfinite(v) for v in (point.x, point.y, point.z)):
                    self.position = point
                    self.last_detection = time.monotonic()
            elif marker.id == 3 and len(marker.points) == 2:
                start, end = marker.points
                self.yaw = math.atan2(end.y - start.y, end.x - start.x)

    def update_display(self):
        if self.pending is not None or not self.client.service_is_ready():
            return
        show = (self.position is not None
                and time.monotonic() - self.last_detection < self.hide_after)
        if not show and not self.visible:
            return
        request = SetEntityState.Request()
        state = request.state
        state.name = 'detected_aruco'
        state.pose.orientation.w = 1.0
        if show:
            # The plate face (model x axis) points along the marker normal.
            state.reference_frame = self.robot_base
            state.pose.position = self.position
            state.pose.orientation.z = math.sin(self.yaw / 2)
            state.pose.orientation.w = math.cos(self.yaw / 2)
        else:
            state.reference_frame = 'world'
            state.pose.position.z = -2.0
        self.pending = self.client.call_async(request)
        self.pending.add_done_callback(lambda future: self.on_update(future, show))

    def on_update(self, future, show):
        self.pending = None
        result = future.result()
        if result is not None and result.success:
            self.visible = show


def main():
    rclpy.init()
    node = ArucoDisplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
