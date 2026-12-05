#!/usr/bin/env python3
"""인식한 ArUco 마커의 위치로 Gazebo의 마커 판(detected_aruco)을 옮기는 노드.

구독: /marker_display/markers (MarkerArray, marker_display.py가 base_link 좌표계로 발행)
호출: /aruco_visualization/set_entity_state (table_world.world의 gazebo_ros_state 플러그인)

마커를 0.5초 동안 찾지 못하면 판을 바닥 아래(z=-2)로 숨긴다.
"""
import math
import time

import rclpy
from gazebo_msgs.srv import SetEntityState
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

# marker_display.py가 발행하는 표시 번호
MARKER_BOX_ID = 1      # 마커 위치 (파란 상자)
NORMAL_ARROW_ID = 3    # 마커 법선 (빨간 화살표)


class ArucoDisplay(Node):
    def __init__(self):
        super().__init__('gazebo_aruco_display')
        self.robot_base = self.declare_parameter('robot_base', 'twolinkbotO::base_link').value
        self.client = self.create_client(SetEntityState, '/aruco_visualization/set_entity_state')
        self.create_subscription(MarkerArray, '/marker_display/markers', self.on_markers, 10)
        self.create_timer(0.1, self.update_display)
        self.position = None
        self.yaw = 0.0
        self.last_detection = 0.0
        self.visible = False
        self.pending = None

    def on_markers(self, message):
        for marker in message.markers:
            if marker.ns != 'marker_display' or marker.header.frame_id != 'base_link':
                continue
            if marker.id == MARKER_BOX_ID:
                if marker.action != Marker.ADD:
                    self.position = None
                    continue
                point = marker.pose.position
                if all(math.isfinite(value) for value in (point.x, point.y, point.z)):
                    self.position = point
                    self.last_detection = time.monotonic()
                self.yaw = 0.0
            elif (marker.id == NORMAL_ARROW_ID and marker.action == Marker.ADD
                  and len(marker.points) == 2):
                # 판의 법선(+x)이 마커 법선 방향을 향하게 한다.
                start, end = marker.points
                self.yaw = math.atan2(end.y - start.y, end.x - start.x)

    def update_display(self):
        if self.pending is not None or not self.client.service_is_ready():
            return
        show = self.position is not None and time.monotonic() - self.last_detection < 0.5
        if not show and not self.visible:
            return
        request = SetEntityState.Request()
        state = request.state
        state.name = 'detected_aruco'
        state.pose.orientation.w = 1.0
        if show:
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
        if future.result().success:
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
