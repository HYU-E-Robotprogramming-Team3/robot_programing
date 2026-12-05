#!/usr/bin/env python3
"""시작할 때 팔을 펴고 한 바퀴 돌려 주변을 스캔한 뒤 처음 팔 모양으로 돌아오는 노드.

구독: robot_state (XYpos)
발행: des_value (CMD), scan_active (std_msgs/Bool, 마지막 값 유지)

scan_active가 true인 동안 tracking_node는 des_value를 보내지 않는다.
스캔이 끝나면 false를 보내고 이 노드는 명령을 멈춘다 (serial_node가 마지막 자세를 유지).
Ctrl+C로 중단하면 지금 자세에 정지 명령을 보낸다.
"""
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool
from twolink_msgs.msg import CMD, XYpos

from twolink_kinematics.scan import DONE, WAIT, ScanConfig, Scanner


class ScanNode(Node):
    def __init__(self):
        super().__init__('scan_node')
        self.rate = self.declare_parameter('rate', 20.0).value
        self.start_delay = self.declare_parameter('start_delay', 0.0).value  # [s] 3DGS 준비 시간
        d = ScanConfig()
        self.scanner = Scanner(ScanConfig(
            sweep_speed=self.declare_parameter('sweep_speed', d.sweep_speed).value,
            joint2_speed=self.declare_parameter('joint2_speed', d.joint2_speed).value,
            direction=1.0 if self.declare_parameter('direction', 1).value >= 0 else -1.0,
            turns=float(self.declare_parameter('turns', d.turns).value)))

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.active_pub = self.create_publisher(Bool, 'scan_active', latched)
        self.cmd_pub = self.create_publisher(CMD, 'des_value', 10)
        self.create_subscription(XYpos, 'robot_state', self.state_callback, 10)
        self.t0 = time.monotonic()
        self.last_log = 0.0
        self.last_phase = None
        self.set_active(True)
        self.timer = self.create_timer(1.0 / self.rate, self.control_step)
        self.get_logger().info(
            f'Scan node: start in {self.start_delay:.0f}s, straighten joint2 -> '
            f'{self.scanner.config.turns:g} turn(s) of joint1 at {self.scanner.config.sweep_speed} rad/s '
            '-> back to the initial arm shape. Keep the area around the robot clear.')

    def set_active(self, active):
        self.active_pub.publish(Bool(data=active))

    def state_callback(self, msg):
        self.scanner.update_state(msg.qpos1, msg.qpos2, time.monotonic())

    def send(self, q):
        cmd = CMD()
        cmd.xdes = 0.0
        cmd.ydes = 0.0
        cmd.q1des = float(q[0])
        cmd.q2des = float(q[1])
        self.cmd_pub.publish(cmd)

    def control_step(self):
        now = time.monotonic()
        s = self.scanner
        if now - self.t0 < self.start_delay:
            return
        q_cmd = s.step(now, 1.0 / self.rate)
        for w in s.warnings:
            self.get_logger().warning(w)
        s.warnings.clear()

        if s.phase != self.last_phase:
            self.last_phase = s.phase
            if s.phase == DONE:
                self.get_logger().info(
                    f'Scan done: holding q=({s.ref[0]:+.3f}, {s.ref[1]:+.3f}), handing over to tracking')
            elif s.phase != WAIT:
                self.get_logger().info(f'Scan phase: {s.phase} -> goal ({s.goal[0]:+.3f}, {s.goal[1]:+.3f})')
        if q_cmd is not None:
            self.send(q_cmd)
        if s.phase == DONE:
            self.set_active(False)
            self.timer.cancel()
            return
        if now - self.last_log >= 2.0:
            self.last_log = now
            if s.phase == WAIT:
                self.get_logger().info('Waiting for robot_state')
            else:
                self.get_logger().info(
                    f'{s.phase}: sweep {100 * s.progress():.0f}%  '
                    f'q=({s.q[0]:+.3f}, {s.q[1]:+.3f}) cmd=({q_cmd[0]:+.3f}, {q_cmd[1]:+.3f})'
                    if q_cmd is not None else f'{s.phase}: robot_state stale, paused')

    def stop(self):
        """중단: 지금 자세에 멈추고 추종에 넘긴다."""
        s = self.scanner
        if s.phase not in (WAIT, DONE) and s.q is not None:
            self.send(s.q)
            self.get_logger().warning(
                f'Scan aborted: stop at q=({s.q[0]:+.3f}, {s.q[1]:+.3f})')
        self.set_active(False)


def main(args=None):
    rclpy.init(args=args)
    node = ScanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    try:
        node.stop()
        time.sleep(0.1)
    except Exception:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
