#!/usr/bin/env python3
"""카메라와 인식 노드를 대신하는 가짜 마커 노드.

구독: robot_state (XYpos)
발행: /aruco/marker (MarkerObservation)

base 좌표계에 놓인 가상의 마커를 현재 카메라 위치에서 보면 어떻게 보일지 계산해서
발행한다. 마커가 시야각이나 거리 범위를 벗어나면 detected=false로 발행한다.
"""
import math

import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from twolink_kinematics.arm_model import ArmGeometry, base_to_camera, camera_pose, wrap_angle
from twolink_msgs.msg import MarkerObservation, XYpos


def observe_marker(q1, q2, marker_x, marker_y, marker_yaw, geometry,
                   fov=math.radians(69.0), min_range=0.1, max_range=1.5):
    """base 좌표계의 마커를 카메라에서 본 결과를 계산한다.

    marker_yaw: base x축에서 마커 법선(마커 앞면이 향하는 방향)까지의 각도 [rad]
    반환: 보이지 않으면 None, 보이면 (x_cam, z_cam, (qx, qy, qz, qw))
    """
    x_cam, z_cam = base_to_camera(q1, q2, marker_x, marker_y, geometry)
    distance = math.hypot(x_cam, z_cam)
    if z_cam <= 0.0 or not min_range <= distance <= max_range:
        return None
    if abs(math.atan2(x_cam, z_cam)) > fov / 2.0:
        return None

    # 카메라 광축 기준으로 본 마커 법선의 각도
    _, _, heading = camera_pose(q1, q2, geometry)
    alpha = wrap_angle(marker_yaw - heading)
    if math.cos(alpha) >= 0.0:
        return None  # 마커 뒷면이 보이는 방향이라 인식할 수 없다.

    # 카메라 좌표계에서 본 마커의 x, y, z축 (마커 y축은 위쪽, z축은 법선)
    rotation = Rotation.from_matrix([
        [-math.cos(alpha), 0.0, -math.sin(alpha)],
        [0.0, -1.0, 0.0],
        [-math.sin(alpha), 0.0, math.cos(alpha)],
    ])
    return x_cam, z_cam, tuple(float(v) for v in rotation.as_quat())


class FakeMarker(Node):
    def __init__(self):
        super().__init__('fake_marker')
        self.rate = self.declare_parameter('rate', 30.0).value                 # 발행 주기 [Hz]
        self.marker_x = self.declare_parameter('marker_x', 0.45).value         # [m]
        self.marker_y = self.declare_parameter('marker_y', 0.0).value          # [m]
        self.marker_yaw = self.declare_parameter('marker_yaw', math.pi).value  # [rad]
        # 마커를 base y축 방향으로 좌우로 흔드는 폭과 주기 (폭이 0이면 고정)
        self.sweep_amplitude = self.declare_parameter('sweep_amplitude', 0.15).value  # [m]
        self.sweep_period = self.declare_parameter('sweep_period', 8.0).value         # [s]
        self.geometry = ArmGeometry()

        self.q = None
        self.elapsed = 0.0
        self.create_subscription(XYpos, 'robot_state', self.state_callback, 10)
        self.marker_pub = self.create_publisher(MarkerObservation, '/aruco/marker', 10)
        self.create_timer(1.0 / self.rate, self.publish_observation)
        self.get_logger().info(
            f'Fake marker started: position=({self.marker_x:.2f}, {self.marker_y:.2f}) m, '
            f'sweep={self.sweep_amplitude:.2f} m / {self.sweep_period:.1f} s')

    def state_callback(self, msg):
        self.q = (msg.qpos1, msg.qpos2)

    def publish_observation(self):
        if self.q is None:
            return  # 카메라 위치를 알기 전에는 발행하지 않는다.
        self.elapsed += 1.0 / self.rate
        offset = 0.0
        if self.sweep_amplitude > 0.0 and self.sweep_period > 0.0:
            offset = self.sweep_amplitude * math.sin(2.0 * math.pi * self.elapsed / self.sweep_period)

        observation = observe_marker(
            self.q[0], self.q[1], self.marker_x, self.marker_y + offset,
            self.marker_yaw, self.geometry)

        msg = MarkerObservation()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_color_optical_frame'
        if observation is None:
            msg.detected = False
            msg.id = -1
        else:
            x_cam, z_cam, quaternion = observation
            msg.detected = True
            msg.id = 0
            msg.pose.position.x = x_cam
            msg.pose.position.y = 0.0
            msg.pose.position.z = z_cam
            (msg.pose.orientation.x, msg.pose.orientation.y,
             msg.pose.orientation.z, msg.pose.orientation.w) = quaternion
        self.marker_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FakeMarker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
