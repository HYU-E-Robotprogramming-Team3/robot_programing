#!/usr/bin/env python3
"""마커 관측값과 로봇 상태를 받아 관절 목표를 발행하는 추종 노드.

구독: /aruco/marker (MarkerObservation), robot_state (XYpos)
발행: des_value (CMD)

계산은 tracker.py의 Tracker가 맡고, 이 파일은 토픽 연결과 로그만 맡는다.
"""
import math
import time

import rclpy
from rclpy.node import Node
from twolink_msgs.msg import CMD, MarkerObservation, XYpos

from twolink_kinematics.tracker import Tracker, TrackerConfig


class TrackingNode(Node):
    def __init__(self):
        super().__init__('tracking_node')
        self.rate = self.declare_parameter('rate', 20.0).value   # 명령 발행 주기 [Hz]
        defaults = TrackerConfig()
        config = TrackerConfig(
            desired_distance=self.declare_parameter(
                'desired_distance', defaults.desired_distance).value,
            facing_weight=self.declare_parameter('facing_weight', defaults.facing_weight).value,
            gain=self.declare_parameter('gain', defaults.gain).value,
            max_joint_vel=self.declare_parameter('max_joint_vel', defaults.max_joint_vel).value,
            max_lead=self.declare_parameter('max_lead', defaults.max_lead).value,
            marker_timeout=self.declare_parameter('marker_timeout', defaults.marker_timeout).value,
            state_latency=self.declare_parameter('state_latency', defaults.state_latency).value,
            max_extrapolation=self.declare_parameter(
                'max_extrapolation', defaults.max_extrapolation).value)
        # Use the image capture time to look up the joint angles (False: latest robot_state).
        self.use_stamp = self.declare_parameter('use_stamp', True).value
        self.stamp_fallbacks = 0
        self.tracker = Tracker(config=config)
        self.last_log = 0.0

        self.create_subscription(MarkerObservation, '/aruco/marker', self.marker_callback, 10)
        self.create_subscription(XYpos, 'robot_state', self.state_callback, 10)
        self.cmd_pub = self.create_publisher(CMD, 'des_value', 10)
        self.create_timer(1.0 / self.rate, self.control_step)
        self.get_logger().info(
            f'Tracking node started: rate={self.rate:.1f} Hz, '
            f'desired_distance={config.desired_distance:.2f} m, use_stamp={self.use_stamp}, '
            f'state_latency={config.state_latency * 1000:.0f} ms')

    def ros_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def state_callback(self, msg):
        self.tracker.update_state(msg.qpos1, msg.qpos2, msg.qvel1, msg.qvel2, time.monotonic(),
                                  stamp=self.ros_now())

    def marker_callback(self, msg):
        if not msg.detected:
            return  # 마커를 못 찾은 프레임은 반영하지 않는다. 계속 못 찾으면 시간 초과로 정지한다.
        position, orientation = msg.pose.position, msg.pose.orientation
        stamp = None
        if self.use_stamp:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            # Missing stamp or a different clock (more than 0.5 s off): use the latest q instead.
            if stamp == 0.0 or abs(self.ros_now() - stamp) > 0.5:
                stamp = None
                self.stamp_fallbacks += 1
                if self.stamp_fallbacks in (1, 100) or self.stamp_fallbacks % 1000 == 0:
                    self.get_logger().warning(
                        f'Marker stamp unusable ({self.stamp_fallbacks} times): '
                        'using the latest joint angles')
        # Timeouts use the receive time (time.monotonic) so they do not depend on the clocks.
        self.tracker.update_marker(
            position.x, position.z,
            (orientation.x, orientation.y, orientation.z, orientation.w), time.monotonic(),
            stamp=stamp)

    def control_step(self):
        tracker = self.tracker
        was_tracking = tracker.tracking
        now = time.monotonic()
        q_cmd = tracker.step(now, 1.0 / self.rate)

        if tracker.tracking and not was_tracking:
            self.get_logger().info('Marker found: tracking')
        elif was_tracking and not tracker.tracking:
            self.get_logger().warning(
                f'Marker lost: stopping at q=({q_cmd[0]:+.3f}, {q_cmd[1]:+.3f})')

        if q_cmd is None:
            if now - self.last_log >= 2.0:
                self.last_log = now
                self.get_logger().info(
                    'Waiting for robot_state' if tracker.q is None else 'Waiting for marker')
            return

        cmd = CMD()
        cmd.xdes = 0.0
        cmd.ydes = 0.0
        cmd.q1des = float(q_cmd[0])
        cmd.q2des = float(q_cmd[1])
        self.cmd_pub.publish(cmd)

        if tracker.tracking and now - self.last_log >= 1.0:
            self.last_log = now
            psi = '' if tracker.psi is None else f', facing={math.degrees(tracker.psi):+.0f} deg'
            self.get_logger().info(
                f'marker=({tracker.p_marker[0]:+.3f}, {tracker.p_marker[1]:+.3f}) m, '
                f'distance={tracker.distance:.2f} m{psi}, '
                f'goal=({tracker.q_goal[0]:+.3f}, {tracker.q_goal[1]:+.3f}), '
                f'cmd=({q_cmd[0]:+.3f}, {q_cmd[1]:+.3f})')


def main(args=None):
    rclpy.init(args=args)
    node = TrackingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
