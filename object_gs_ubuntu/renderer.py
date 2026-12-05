"""Renders background + rigidly moving object Gaussians with the MonoGS rasterizer.

The object set lives in its own (marker/object) frame. Before rasterization its
means and rotations are moved into the world frame in PyTorch, so gradients flow
both into the Gaussian parameters and into the object pose (autograd).
"""

import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from geometry import inv_T, matrix_to_quat, quat_mul


def projection_matrix(K, W, H, znear=0.01, zfar=100.0):
    """Same convention as MonoGS getProjectionMatrix2 (pixel u = fx*x/z + cx)."""
    fx, fy, cx, cy = (float(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    P = torch.zeros(4, 4)
    P[0, 0] = 2 * fx / W
    P[1, 1] = 2 * fy / H
    P[0, 2] = (2 * cx - W) / W
    P[1, 2] = (2 * cy - H) / H
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


class Renderer:
    def __init__(self, K, W, H, device="cuda", bg_color=(0.0, 0.0, 0.0)):
        self.K = torch.as_tensor(K, dtype=torch.float32)
        self.W, self.H = int(W), int(H)
        self.device = device
        self.P_T_cpu = projection_matrix(self.K, W, H).T.contiguous()
        self.P_T = self.P_T_cpu.to(device)
        self.tanfovx = W / (2 * float(self.K[0, 0]))
        self.tanfovy = H / (2 * float(self.K[1, 1]))
        self.bg = torch.tensor(bg_color, dtype=torch.float32, device=device)
        self._zero_tau = torch.zeros(1, 3, device=device)

    def _part_tensors(self, part):
        """part = (source, T_world_part or None). source: GaussianSet or snapshot dict.
        T may live on CPU (preferred: tiny pose math on the GPU is dominated by kernel
        launch overhead) and may require grad (object pose refinement)."""
        src, T = part
        if isinstance(src, dict):
            means, scales, rots, opac, cols = (src[k] for k in ("means", "scales", "rotations", "opacities", "colors"))
        else:
            means, scales, rots, opac, cols = src.means, src.scales, src.rotations, src.opacities, src.colors
        if T is not None:
            T = torch.as_tensor(T, dtype=torch.float32).cpu()
            q = matrix_to_quat(T[:3, :3])
            packed = torch.cat([T[:3, :3].reshape(9), T[:3, 3], q]).to(self.device)  # one copy
            R, t, q = packed[:9].view(3, 3), packed[9:12], packed[12:]
            means = means @ R.T + t
            rots = quat_mul(q.expand_as(rots), rots)
        return means, scales, rots, opac, cols

    def render(self, T_world_cam, parts, scale_modifier=1.0):
        """Returns dict(rgb (3,H,W), depth (H,W) normalized by alpha, alpha (H,W),
        means2d (N,3) with .grad after backward, radii, slices[list of (start,end)])."""
        tensors = [self._part_tensors(p) for p in parts if len(p[0]["means"] if isinstance(p[0], dict) else p[0]) > 0]
        if not tensors:
            z = torch.zeros(self.H, self.W, device=self.device)
            return {"rgb": torch.zeros(3, self.H, self.W, device=self.device), "depth": z, "alpha": z,
                    "means2d": None, "radii": None, "slices": []}
        cols = list(zip(*tensors))
        means, scales, rots, opac, colors = (torch.cat(c, 0) for c in cols)
        slices, s = [], 0
        for p in parts:
            n = len(p[0]["means"]) if isinstance(p[0], dict) else len(p[0])
            slices.append((s, s + n))
            s += n

        Twc = torch.as_tensor(T_world_cam, dtype=torch.float32).detach().cpu()
        view_c = inv_T(Twc).T.contiguous()
        full_c = view_c @ self.P_T_cpu
        mats = torch.cat([view_c.reshape(16), full_c.reshape(16), Twc[:3, 3]]).to(self.device)
        view, full, campos = mats[:16].view(4, 4), mats[16:32].view(4, 4), mats[32:35]
        settings = GaussianRasterizationSettings(
            image_height=self.H, image_width=self.W, tanfovx=self.tanfovx, tanfovy=self.tanfovy,
            bg=self.bg, scale_modifier=scale_modifier, viewmatrix=view, projmatrix=full,
            projmatrix_raw=self.P_T, sh_degree=0, campos=campos, prefiltered=False, debug=False,
        )
        means2d = torch.zeros_like(means, requires_grad=True) + 0
        try:
            means2d.retain_grad()
        except RuntimeError:
            pass
        rgb, radii, depth, alpha, _ = GaussianRasterizer(settings)(
            means3D=means, means2D=means2d, opacities=opac, colors_precomp=colors,
            scales=scales, rotations=rots, theta=self._zero_tau, rho=self._zero_tau,
        )
        alpha = alpha.squeeze(0)
        depth = depth.squeeze(0) / alpha.clamp_min(1e-4)
        return {"rgb": rgb, "depth": depth, "alpha": alpha, "means2d": means2d,
                "radii": radii, "slices": slices}
