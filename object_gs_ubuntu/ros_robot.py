"""Eye-in-hand camera pose from the twolink robot over ROS 2.

RosArmReader subscribes to `robot_state` (twolink_msgs/XYpos), keeps a short history of
joint angles and returns the link2 pose (frame at the joint2 axis, rotated by q1 + q2)
in the robot base frame at the camera timestamp. arm_T_ee_cam() turns the camera mount
(camera_x, camera_y, camera_yaw from twolink_kinematics.arm_model.ArmGeometry) into the
4x4 link2 -> camera transform, so the robot controller and 3DGS share one set of numbers.

Needs `source /opt/ros/humble/setup.bash` and the workspace `install/setup.bash`.
"""
import bisect
import collections
import math
import threading

import numpy as np

from camera_pose import RobotStateReader


def arm_geometry(overrides=None):
    """ArmGeometry from twolink_kinematics (single source of the robot dimensions)."""
    try:
        from twolink_kinematics.arm_model import ArmGeometry
    except ImportError as e:
        raise RuntimeError("twolink_kinematics not found. Build the workspace and run: "
                           "source ~/Desktop/robot_programing-main/install/setup.bash") from e
    return ArmGeometry(**(overrides or {}))


def arm_T_ee_cam(geometry):
    """link2 frame (x along link2, z up) -> OpenCV camera frame (z optical axis,
    x image right, y image down). The camera looks horizontally, camera_yaw from link2 x."""
    s, c = math.sin(geometry.camera_yaw), math.cos(geometry.camera_yaw)
    T = np.eye(4)
    T[:3, 0] = [s, -c, 0.0]   # image right
    T[:3, 1] = [0.0, 0.0, -1.0]  # image down
    T[:3, 2] = [c, s, 0.0]    # optical axis
    T[:3, 3] = [geometry.camera_x, geometry.camera_y, 0.0]
    return T


class RosArmReader(RobotStateReader):
    def __init__(self, topic="robot_state", history_s=3.0, max_kf_vel=0.3,
                 vel_window_s=0.2, state_latency_s=0.0, timeout=10.0, geometry=None):
        try:
            import rclpy
            from twolink_msgs.msg import XYpos
        except ImportError as e:
            raise RuntimeError("rclpy / twolink_msgs not found. Run: source /opt/ros/humble/setup.bash "
                               "&& source ~/Desktop/robot_programing-main/install/setup.bash") from e

        self.geometry = arm_geometry(geometry)
        self.history_s = history_s
        self.max_kf_vel = max_kf_vel      # [rad/s] faster -> image/joint mismatch, no keyframe
        self.window = vel_window_s
        self.latency = state_latency_s    # robot_state arrives this late after the real motion
        self.lock = threading.Lock()
        self.t = collections.deque()   # receive time [s, ROS clock]
        self.q = collections.deque()   # (q1, q2, |qvel| max)
        first = threading.Event()

        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("object_gs_arm_reader")

        def on_state(msg):
            now = self.node.get_clock().now().nanoseconds * 1e-9 - self.latency
            with self.lock:
                self.t.append(now)
                self.q.append((msg.qpos1, msg.qpos2, max(abs(msg.qvel1), abs(msg.qvel2))))
                while self.t and now - self.t[0] > self.history_s:
                    self.t.popleft()
                    self.q.popleft()
            first.set()

        self.node.create_subscription(XYpos, topic, on_state, 10)
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

        print(f"[robot] waiting for {topic} ...")
        if not first.wait(timeout):
            raise RuntimeError(f"no messages on {topic}. Is serial_node running?")
        print(f"[robot] link1={self.geometry.link1_length} m  camera=({self.geometry.camera_x}, "
              f"{self.geometry.camera_y}) m  yaw={self.geometry.camera_yaw} rad")

    def joints(self, timestamp):
        """(q1, q2) linearly interpolated at `timestamp`; clamped to the newest/oldest sample."""
        with self.lock:
            ts, qs = list(self.t), list(self.q)
        i = bisect.bisect_left(ts, timestamp)
        if i <= 0:
            return qs[0][:2]
        if i >= len(ts):
            return qs[-1][:2]
        a = (timestamp - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-9)
        return tuple((1 - a) * qs[i - 1][k] + a * qs[i][k] for k in (0, 1))

    def get_T_base_ee(self, timestamp):
        q1, q2 = self.joints(timestamp)
        L1, th = self.geometry.link1_length, q1 + q2
        T = np.eye(4)
        T[:2, :2] = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
        T[:2, 3] = [L1 * math.cos(q1), L1 * math.sin(q1)]
        return T

    def is_stationary(self, timestamp):
        with self.lock:
            near = [q[2] for t, q in zip(self.t, self.q) if abs(t - timestamp) <= self.window]
            newest = self.t[-1] if self.t else -1e9
        if timestamp - newest > 0.5:  # no fresh robot_state -> pose unknown, don't map
            return False
        return bool(near) and max(near) < self.max_kf_vel

    def close(self):
        try:
            self.executor.shutdown()
            self.node.destroy_node()
        except Exception:
            pass
