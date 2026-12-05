"""Rigid-transform helpers (torch + numpy).

Conventions
- T_a_b : 4x4 matrix mapping points expressed in frame b into frame a.
- Cameras use the OpenCV convention: x right, y down, z forward.
- Quaternions are (w, x, y, z), which is what the rasterizer expects.
"""
import numpy as np
import torch


# ----------------------------------------------------------------------------- torch
def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack(
        [z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z],
        dim=-1,
    ).reshape(*v.shape[:-1], 3, 3)


def so3_exp(w):
    theta = w.norm(dim=-1, keepdim=True).unsqueeze(-1)  # (...,1,1)
    K = skew(w)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    small = theta < 1e-6
    theta_s = torch.where(small, torch.ones_like(theta), theta)
    A = torch.where(small, 1.0 - theta**2 / 6.0, torch.sin(theta_s) / theta_s)
    B = torch.where(small, 0.5 - theta**2 / 24.0, (1.0 - torch.cos(theta_s)) / theta_s**2)
    return I + A * K + B * (K @ K)


def se3_exp(xi):
    """xi = (rho[3], omega[3]) -> 4x4. Differentiable."""
    rho, w = xi[..., :3], xi[..., 3:]
    theta = w.norm(dim=-1, keepdim=True).unsqueeze(-1)
    K = skew(w)
    I = torch.eye(3, device=xi.device, dtype=xi.dtype).expand_as(K)
    small = theta < 1e-6
    theta_s = torch.where(small, torch.ones_like(theta), theta)
    B = torch.where(small, 0.5 - theta**2 / 24.0, (1.0 - torch.cos(theta_s)) / theta_s**2)
    C = torch.where(small, 1.0 / 6.0 - theta**2 / 120.0, (theta_s - torch.sin(theta_s)) / theta_s**3)
    R = so3_exp(w)
    V = I + B * K + C * (K @ K)
    t = (V @ rho.unsqueeze(-1)).squeeze(-1)
    T = torch.zeros(*xi.shape[:-1], 4, 4, device=xi.device, dtype=xi.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def matrix_to_quat(R):
    """Rotation matrix (...,3,3) -> quaternion (...,4) wxyz. Differentiable, robust."""
    m = R
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cands = torch.stack(
        [
            torch.stack([1 + tr, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1),
            torch.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]], -1),
            torch.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1]], -1),
            torch.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1),
        ],
        dim=-2,
    )  # (...,4,4): row i is candidate built around component i
    diag = torch.stack(
        [1 + tr, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
         1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)
    idx = diag.argmax(-1)
    q = torch.gather(cands, -2, idx[..., None, None].expand(*idx.shape, 1, 4)).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def inv_T(T):
    R, t = T[..., :3, :3], T[..., :3, 3:]
    out = torch.zeros_like(T)
    out[..., :3, :3] = R.transpose(-1, -2)
    out[..., :3, 3:] = -R.transpose(-1, -2) @ t
    out[..., 3, 3] = 1.0
    return out


def transform_points(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def look_at(eye, target, up=(0.0, -1.0, 0.0)):
    """Camera-to-world (OpenCV) looking from eye at target. numpy -> numpy 4x4."""
    eye, target, up = map(lambda v: np.asarray(v, np.float64), (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


# ----------------------------------------------------------------------------- numpy
def np_T(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = np.asarray(t).reshape(3)
    return T


def np_inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return np_T(R.T, -R.T @ t)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def np_quat_from_R(R):
    q = matrix_to_quat(torch.as_tensor(R, dtype=torch.float64)).numpy()
    return q if q[0] >= 0 else -q


def np_R_from_quat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def np_slerp(q0, q1, a):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def rotation_angle_deg(R):
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
