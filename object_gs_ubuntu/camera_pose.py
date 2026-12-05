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
    """T_world_cam = T_world_base @ FK(q(t)) @ T_ee_cam.

    anchor_first=True puts the world frame at the first camera pose (like the fixed-camera
    mode), so the viewer keeps its "y down, z forward" convention; robot motion is then
    expressed relative to where the camera started."""

    def __init__(self, reader: RobotStateReader, T_ee_cam, anchor_first=True):
        self.reader = reader
        self.T_ee_cam = np.asarray(T_ee_cam, np.float64)
        self.anchor_first = anchor_first
        self.T_world_base = None if anchor_first else np.eye(4)

    def get(self, timestamp):
        T_base_cam = self.reader.get_T_base_ee(timestamp) @ self.T_ee_cam
        if self.T_world_base is None:
            self.T_world_base = np.linalg.inv(T_base_cam)
        return self.T_world_base @ T_base_cam

    def base_in_world(self):
        """Robot base origin (joint1 axis at camera height) in the world frame."""
        return np.zeros(3) if self.T_world_base is None else self.T_world_base[:3, 3].copy()

    def is_stationary(self, timestamp):
        return self.reader.is_stationary(timestamp)
