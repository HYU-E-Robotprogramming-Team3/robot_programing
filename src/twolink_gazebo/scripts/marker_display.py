#!/usr/bin/env python3
"""마커 인식 결과와 로봇 상태를 RViz에 표시하는 노드.

구독: /aruco/marker (MarkerObservation), robot_state (XYpos)
발행: /marker_display/markers (MarkerArray, base_link 좌표계)

표시 내용: 카메라 위치(초록 공), 마커(파란 상자), 카메라에서 마커까지의 시선(노란 선),
마커 법선(빨간 화살표). 마커를 찾지 못하면 카메라 위치만 표시한다.
"""
import math

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from twolink_kinematics.arm_model import (
    ArmGeometry, camera_pose, camera_to_base, marker_normal_in_camera)
from twolink_msgs.msg import MarkerObservation, XYpos
from visualization_msgs.msg import Marker, MarkerArray

CAMERA_HEIGHT = 0.20   # base_link 기준 카메라 높이 [m]. 표시에만 쓴다.


class MarkerDisplay(Node):
    def __init__(self):
        super().__init__('marker_display')
        self.geometry = ArmGeometry()
        self.q = None
        self.create_subscription(XYpos, 'robot_state', self.state_callback, 10)
        self.create_subscription(MarkerObservation, '/aruco/marker', self.marker_callback, 10)
        self.viz_pub = self.create_publisher(MarkerArray, '/marker_display/markers', 10)
        self.get_logger().info('Marker display started: publishing /marker_display/markers')

    def state_callback(self, msg):
        self.q = (msg.qpos1, msg.qpos2)

    def make_marker(self, marker_id, marker_type, rgb, scale):
        marker = Marker()
        marker.header.frame_id = 'base_link'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'marker_display'
        marker.id = marker_id
        marker.type = marker_type
        marker.action = Marker.ADD
        marker.scale.x, marker.scale.y, marker.scale.z = scale
        marker.color.r, marker.color.g, marker.color.b = rgb
        marker.color.a = 1.0
        marker.pose.orientation.w = 1.0
        marker.lifetime.nanosec = int(0.5e9)   # 갱신이 끊기면 0.5초 뒤에 화면에서 사라진다.
        return marker

    def marker_callback(self, msg):
        if self.q is None:
            return   # 카메라 위치를 알기 전에는 표시할 수 없다.
        cam_x, cam_y, heading = camera_pose(self.q[0], self.q[1], self.geometry)
        camera_point = Point(x=cam_x, y=cam_y, z=CAMERA_HEIGHT)

        camera = self.make_marker(0, Marker.SPHERE, (0.1, 0.9, 0.1), (0.03, 0.03, 0.03))
        camera.pose.position = camera_point
        markers = [camera]

        if msg.detected:
            position, q = msg.pose.position, msg.pose.orientation
            x, y = camera_to_base(self.q[0], self.q[1], position.x, position.z, self.geometry)
            # 카메라 좌표계의 y는 아래쪽이므로 높이는 반대 부호로 더한다.
            marker_point = Point(x=x, y=y, z=CAMERA_HEIGHT - position.y)

            box = self.make_marker(1, Marker.CUBE, (0.1, 0.3, 1.0), (0.06, 0.06, 0.06))
            box.pose.position = marker_point
            ray = self.make_marker(2, Marker.LINE_STRIP, (1.0, 0.9, 0.1), (0.005, 0.0, 0.0))
            ray.points = [camera_point, marker_point]

            normal_x, normal_z = marker_normal_in_camera(q.x, q.y, q.z, q.w)
            normal_angle = heading + math.atan2(-normal_x, normal_z)
            arrow = self.make_marker(3, Marker.ARROW, (1.0, 0.2, 0.2), (0.008, 0.016, 0.02))
            arrow.points = [marker_point,
                            Point(x=x + 0.12 * math.cos(normal_angle),
                                  y=y + 0.12 * math.sin(normal_angle), z=marker_point.z)]
            markers += [box, ray, arrow]

        self.viz_pub.publish(MarkerArray(markers=markers))


def main(args=None):
    rclpy.init(args=args)
    node = MarkerDisplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
