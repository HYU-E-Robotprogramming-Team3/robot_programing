"""A set of 3D Gaussians with its own Adam optimizer, densification and PLY export.

Colors are stored as RGB logits and passed to the rasterizer as precomputed colors
(no view dependence). That sidesteps the "specular rotates with the object" issue
for the object set entirely; SH can be added later if needed.
"""
import numpy as np
import torch
from simple_knn._C import distCUDA2

PARAMS = ("means", "log_scales", "quats", "opacity_logits", "color_logits")


def inverse_sigmoid(x):
    return torch.log(x / (1 - x))


class GaussianSet:
    def __init__(self, name, lr, max_gaussians=200_000, device="cuda"):
        self.name = name
        self.lr = dict(lr)
        self.max_gaussians = max_gaussians
        self.device = device
        for p in PARAMS:
            dim = {"means": 3, "log_scales": 3, "quats": 4, "opacity_logits": 1, "color_logits": 3}[p]
            setattr(self, p, torch.nn.Parameter(torch.zeros(0, dim, device=device)))
        self.optimizer = torch.optim.Adam(
            [{"params": [getattr(self, p)], "lr": self.lr[p], "name": p} for p in PARAMS], eps=1e-15
        )
        self._reset_stats()

    # ------------------------------------------------------------------ properties
    def __len__(self):
        return self.means.shape[0]

    @property
    def scales(self):
        return torch.exp(self.log_scales)

    @property
    def rotations(self):
        return torch.nn.functional.normalize(self.quats, dim=-1)

    @property
    def opacities(self):
        return torch.sigmoid(self.opacity_logits)

    @property
    def colors(self):
        return torch.sigmoid(self.color_logits)

    def _reset_stats(self):
        n = len(self)
        self.grad_accum = torch.zeros(n, device=self.device)
        self.grad_count = torch.zeros(n, device=self.device)

    # ------------------------------------------------------------------ growth
    @torch.no_grad()
    def add_points(self, xyz, rgb, min_scale=1e-3, max_scale=0.05, opacity=0.5):
        """xyz (N,3) in this set's frame, rgb (N,3) in [0,1]."""
        if xyz.shape[0] == 0:
            return 0
        room = self.max_gaussians - len(self)
        if room <= 0:
            return 0
        if xyz.shape[0] > room:
            keep = torch.randperm(xyz.shape[0], device=xyz.device)[:room]
            xyz, rgb = xyz[keep], rgb[keep]
        # kNN among the new points only: O(new) instead of O(all) per keyframe
        if xyz.shape[0] >= 4:
            d2 = distCUDA2(xyz.float().contiguous())
        else:
            d2 = torch.full((xyz.shape[0],), min_scale**2, device=xyz.device)
        s = torch.sqrt(d2.clamp_min(1e-12)).clamp(min_scale, max_scale)
        new = {
            "means": xyz.float(),
            "log_scales": torch.log(s)[:, None].repeat(1, 3),
            "quats": torch.tensor([1.0, 0, 0, 0], device=self.device).repeat(xyz.shape[0], 1),
            "opacity_logits": inverse_sigmoid(torch.full((xyz.shape[0], 1), opacity, device=self.device)),
            "color_logits": inverse_sigmoid(rgb.float().clamp(0.02, 0.98)),
        }
        self._cat(new)
        return xyz.shape[0]

    def _cat(self, new):
        n_new = new["means"].shape[0]
        for group in self.optimizer.param_groups:
            name = group["name"]
            old = group["params"][0]
            ext = new[name]
            state = self.optimizer.state.get(old, None)
            param = torch.nn.Parameter(torch.cat([old.detach(), ext], 0))
            if state is not None:
                state["exp_avg"] = torch.cat([state["exp_avg"], torch.zeros_like(ext)], 0)
                state["exp_avg_sq"] = torch.cat([state["exp_avg_sq"], torch.zeros_like(ext)], 0)
                del self.optimizer.state[old]
                self.optimizer.state[param] = state
            group["params"][0] = param
            setattr(self, name, param)
        self.grad_accum = torch.cat([self.grad_accum, torch.zeros(n_new, device=self.device)])
        self.grad_count = torch.cat([self.grad_count, torch.zeros(n_new, device=self.device)])

    def _keep(self, mask):
        for group in self.optimizer.param_groups:
            name = group["name"]
            old = group["params"][0]
            state = self.optimizer.state.get(old, None)
            param = torch.nn.Parameter(old.detach()[mask])
            if state is not None:
                state["exp_avg"] = state["exp_avg"][mask]
                state["exp_avg_sq"] = state["exp_avg_sq"][mask]
                del self.optimizer.state[old]
                self.optimizer.state[param] = state
            group["params"][0] = param
            setattr(self, name, param)
        self.grad_accum = self.grad_accum[mask]
        self.grad_count = self.grad_count[mask]

    @torch.no_grad()
    def accumulate_grad(self, means2d_grad, visible):
        """means2d_grad: (N,3 or 2) screen-space grad slice for this set; visible (N,) bool."""
        v = visible.float()  # masked add instead of boolean indexing (no host sync)
        self.grad_accum += means2d_grad[:, :2].norm(dim=-1) * v
        self.grad_count += v

    @torch.no_grad()
    def densify_and_prune(self, grad_th=2e-4, min_opacity=0.01, max_scale=0.1, split_scale=0.01):
        if len(self) == 0:
            return
        avg = self.grad_accum / self.grad_count.clamp_min(1)
        big_grad = avg > grad_th
        smax = self.scales.max(dim=-1).values
        room = self.max_gaussians - len(self)

        # clone small gaussians with large gradient
        clone = big_grad & (smax <= split_scale)
        # split large gaussians with large gradient into two smaller ones
        split = big_grad & (smax > split_scale)
        if room > 0 and (clone.any() or split.any()):
            idx_c = clone.nonzero().squeeze(-1)[: room // 2]
            idx_s = split.nonzero().squeeze(-1)[: max(0, room - idx_c.numel()) // 2]
            new = {p: getattr(self, p).detach()[idx_c].clone() for p in PARAMS}
            if idx_s.numel():
                s = self.scales[idx_s]
                R = quat_to_R(self.rotations[idx_s])
                samples = []
                for _ in range(2):
                    off = (R @ (torch.randn_like(s) * s)[..., None]).squeeze(-1)
                    samples.append(self.means[idx_s] + off)
                sp = {p: getattr(self, p).detach()[idx_s].repeat(2, 1) for p in PARAMS}
                sp["means"] = torch.cat(samples)
                sp["log_scales"] = torch.log(s / 1.6).repeat(2, 1)
                new = {p: torch.cat([new[p], sp[p]]) for p in PARAMS}
            self._cat(new)
            if idx_s.numel():  # remove the originals that were split
                keep = torch.ones(len(self), dtype=torch.bool, device=self.device)
                keep[idx_s] = False
                self._keep(keep)

        smax = self.scales.max(dim=-1).values
        prune = (self.opacities.squeeze(-1) < min_opacity) | (smax > max_scale)
        if prune.any():
            self._keep(~prune)
        self._reset_stats()

    @torch.no_grad()
    def reset_opacity(self, value=0.05):
        cur = self.opacities
        self.opacity_logits.data = inverse_sigmoid(torch.minimum(cur, torch.full_like(cur, value)))
        st = self.optimizer.state.get(self.opacity_logits, None)
        if st is not None:
            st["exp_avg"].zero_()
            st["exp_avg_sq"].zero_()

    # ------------------------------------------------------------------ misc
    @torch.no_grad()
    def snapshot(self):
        """Detached copy for the viewer thread."""
        return {
            "means": self.means.detach().clone(),
            "scales": self.scales.detach().clone(),
            "rotations": self.rotations.detach().clone(),
            "opacities": self.opacities.detach().clone(),
            "colors": self.colors.detach().clone(),
        }

    @torch.no_grad()
    def save_ply(self, path):
        """Standard 3DGS PLY (opens in SuperSplat / other 3DGS viewers)."""
        from plyfile import PlyData, PlyElement

        C0 = 0.28209479177387814
        xyz = self.means.detach().cpu().numpy()
        f_dc = ((self.colors.detach() - 0.5) / C0).cpu().numpy()
        opac = self.opacity_logits.detach().cpu().numpy()
        scale = self.log_scales.detach().cpu().numpy()
        rot = self.rotations.detach().cpu().numpy()
        names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                 "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        data = np.concatenate([xyz, np.zeros_like(xyz), f_dc, opac, scale, rot], axis=1)
        arr = np.empty(data.shape[0], dtype=[(n, "f4") for n in names])
        for i, n in enumerate(names):
            arr[n] = data[:, i]
        PlyData([PlyElement.describe(arr, "vertex")]).write(path)


def quat_to_R(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)
