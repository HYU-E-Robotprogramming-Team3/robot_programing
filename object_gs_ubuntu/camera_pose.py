"""Where is the camera? (world = robot base frame)

- StaticCameraPose : fixed camera (phase 1). T_world_cam is constant.
- RobotCameraPose  : eye-in-hand RealSense. T_world_cam = FK(q(t)) @ T_ee_cam.
  Implement RobotStateReader for your arm (SDK / socket / ROS bridge).
"""
import numpy as np


class StaticCameraPose:
    def __init__(self, T_world_cam=None):
        self.T = np.eye(4) if T_world_cam is None else np.asarray(T_world_cam, np.float64)

    def get(self, timestamp):
        return self.T.copy()

    def is_stationary(self, timestamp):
        return True


class RobotStateReader:
    """Interface to implement for a specific robot arm."""

    def get_T_base_ee(self, timestamp):
        """End-effector pose in the base frame at `timestamp` (seconds, same clock as
        the camera). Interpolate between joint-state samples if possible."""
        raise NotImplementedError

    def is_stationary(self, timestamp):
        """True while the arm is (nearly) still. Used for 'stop-and-shoot' keyframes."""
        return True


class RobotCameraPose:
    def __init__(self, reader: RobotStateReader, T_ee_cam):
        self.reader = reader
        self.T_ee_cam = np.asarray(T_ee_cam, np.float64)

    def get(self, timestamp):
        return self.reader.get_T_base_ee(timestamp) @ self.T_ee_cam

    def is_stationary(self, timestamp):
        return self.reader.is_stationary(timestamp)
