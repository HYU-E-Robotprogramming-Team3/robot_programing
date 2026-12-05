"""Mapping thread: keyframes -> background + object Gaussians.

Loss per keyframe:  (1-l)*L1(rgb) + l*(1-SSIM) + beta*L1(depth) + gamma*L_iso
Object pose per keyframe: T_world_obj = T_world_obj_measured @ exp(xi_k),
xi_k is learned (enabled after a warm-up) with a small learning rate.
"""
import random
import threading
import time
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from gaussians import GaussianSet
from geometry import inv_T, se3_exp
from renderer import Renderer


# ----------------------------------------------------------------------------- SSIM
def _gauss_window(size=11, sigma=1.5, device="cuda"):
    g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).expand(3, 1, size, size).contiguous()


def ssim_map(a, b, win):
    a, b = a[None], b[None]
    mu_a = F.conv2d(a, win, padding=5, groups=3)
    mu_b = F.conv2d(b, win, padding=5, groups=3)
    s_a = F.conv2d(a * a, win, padding=5, groups=3) - mu_a**2
    s_b = F.conv2d(b * b, win, padding=5, groups=3) - mu_b**2
    s_ab = F.conv2d(a * b, win, padding=5, groups=3) - mu_a * mu_b
    C1, C2 = 0.01**2, 0.03**2
    m = ((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a**2 + mu_b**2 + C1) * (s_a + s_b + C2))
    return m[0].mean(0)


# ----------------------------------------------------------------------------- data
@dataclass
class Keyframe:
    idx: int
    rgb: torch.Tensor          # (3,H,W) float [0,1]
    depth: torch.Tensor        # (H,W) meters, 0 = invalid
    mask: torch.Tensor         # (H,W) bool, pixels used in the loss
    T_world_cam: torch.Tensor  # (4,4)
    T_world_obj: torch.Tensor  # (4,4) measured (marker)

    def __post_init__(self):
        self.mask_f = self.mask.float()
        self.depth_valid_f = (self.mask & (self.depth > 0)).float()
        self.n_mask = self.mask_f.sum().clamp_min(1.0)
        self.n_depth = self.depth_valid_f.sum().clamp_min(1.0)


class Mapper:
    def __init__(self, K, W, H, cfg, device="cuda"):
        self.cfg = cfg
        self.device = device
        # Mapping may run at a lower resolution than the camera (speed).
        s = float(cfg.get("downscale", 1.0))
        K = np.asarray(K, np.float64).copy()
        if s != 1.0:
            W, H = int(round(W * s)), int(round(H * s))
            K[:2] *= s
        self.scale = s
        self.K = torch.tensor(K, dtype=torch.float32, device=device)
        self.W, self.H = W, H
        self.renderer = Renderer(K, W, H, device=device)
        lr = cfg["lr"]
        self.bg = GaussianSet("background", lr, max_gaussians=cfg["max_gaussians_bg"])
        self.obj = GaussianSet("object", lr, max_gaussians=cfg["max_gaussians_obj"])
        self.bbox_min = torch.tensor(cfg["object_bbox_min"], dtype=torch.float32, device=device)
        self.bbox_max = torch.tensor(cfg["object_bbox_max"], dtype=torch.float32, device=device)
        self.keyframes = []
        # per-keyframe object pose corrections, all in ONE tensor (row = keyframe idx);
        # one param group per keyframe made Adam's step O(#keyframes) in Python.
        self.xi_all = torch.nn.Parameter(torch.zeros(256, 6))  # CPU on purpose
        self.pose_opt = torch.optim.Adam([self.xi_all], lr=cfg["lr_pose"])
        self.win = _gauss_window(device=device)
        self.iteration = 0
        self._pending = []
        self._pending_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._snap = None
        self._running = False
        self._thread = None
        self.stats = {"iter": 0, "keyframes": 0, "n_bg": 0, "n_obj": 0, "loss": 0.0, "it_per_s": 0.0}
        v, u = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
        self._rays = torch.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1],
                                  torch.ones_like(u, dtype=torch.float32)], -1).float()

    # ------------------------------------------------------------------ public API
    def add_keyframe(self, color_bgr, depth, T_world_cam, T_world_obj, loss_mask=None, prescaled=False):
        """Thread-safe. color_bgr uint8 (H,W,3), depth float32 meters, poses 4x4 numpy.
        prescaled=True: images are already at mapping resolution."""
        if self.scale != 1.0 and not prescaled:
            import cv2

            size = (self.W, self.H)
            color_bgr = cv2.resize(color_bgr, size, interpolation=cv2.INTER_AREA)
            if depth is not None:
                depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
            if loss_mask is not None:
                loss_mask = cv2.resize(loss_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        with self._pending_lock:
            self._pending.append((color_bgr.copy(), None if depth is None else depth.copy(),
                                  np.asarray(T_world_cam).copy(), np.asarray(T_world_obj).copy(),
                                  None if loss_mask is None else loss_mask.copy()))

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def snapshot(self):
        return self._snap

    def latest_object_correction(self):
        """Correction xi of the most recent keyframe (applied to live display)."""
        with self._model_lock:
            if not self.keyframes:
                return np.eye(4)
            return se3_exp(self.xi_all[self.keyframes[-1].idx].detach()).cpu().numpy()

    def save(self, out_dir):
        import os

        os.makedirs(out_dir, exist_ok=True)
        with self._model_lock:
            self.obj.save_ply(os.path.join(out_dir, "object.ply"))
            self.bg.save_ply(os.path.join(out_dir, "background.ply"))
            poses = {kf.idx: self._obj_pose(kf, False).detach().cpu().numpy().tolist()
                     for kf in self.keyframes}
        import json

        with open(os.path.join(out_dir, "keyframe_object_poses.json"), "w") as f:
            json.dump(poses, f)

    # ------------------------------------------------------------------ internals
    def _to_kf(self, item):
        color_bgr, depth, T_wc, T_wo, mask = item
        rgb = torch.from_numpy(color_bgr[..., ::-1].copy()).to(self.device).permute(2, 0, 1).float() / 255.0
        d = torch.zeros(self.H, self.W, device=self.device) if depth is None else \
            torch.from_numpy(depth).to(self.device).float()
        dmin, dmax = self.cfg["depth_min"], self.cfg["depth_max"]
        d = torch.where((d > dmin) & (d < dmax), d, torch.zeros_like(d))
        m = torch.ones(self.H, self.W, dtype=torch.bool, device=self.device) if mask is None else \
            torch.from_numpy(mask).to(self.device).bool()
        kf = Keyframe(len(self.keyframes), rgb, d, m,
                      torch.tensor(T_wc, dtype=torch.float32),   # CPU
                      torch.tensor(T_wo, dtype=torch.float32))   # CPU
        if not self.cfg.get("reconstruct_object", True):
            # tracking mode: the marked thing moves -> keep it out of the (static) background
            kf = replace(kf, mask=kf.mask & ~self._dynamic_mask(kf))
        return kf

    @torch.no_grad()
    def _dynamic_mask(self, kf):
        """Pixels whose 3D point lies inside the box around the marker (dilated)."""
        valid = kf.depth > 0
        p_cam = self._rays * kf.depth[..., None]
        Twc = kf.T_world_cam.to(self.device)
        T_ow = inv_T(kf.T_world_obj).to(self.device) @ Twc  # camera -> object frame
        p_obj = p_cam @ T_ow[:3, :3].T + T_ow[:3, 3]
        inside = ((p_obj >= self.bbox_min) & (p_obj <= self.bbox_max)).all(-1) & valid
        k = int(self.cfg.get("dynamic_mask_dilate", 9)) | 1
        return F.max_pool2d(inside[None, None].float(), k, 1, k // 2)[0, 0] > 0

    def _obj_pose(self, kf, refine):
        xi = self.xi_all[kf.idx]
        dT = se3_exp(xi if refine else xi.detach())
        return kf.T_world_obj @ dT

    @torch.no_grad()
    def _insert_points(self, kf):
        stride = self.cfg["init_stride"] if not self.keyframes else self.cfg["add_stride"]
        valid = (kf.depth > 0) & kf.mask
        # drop "flying pixels" at depth discontinuities (they become floaters)
        d = kf.depth[None, None]
        dmax = F.max_pool2d(d, 5, 1, 2)[0, 0]
        dmin = -F.max_pool2d(-torch.where(d > 0, d, torch.full_like(d, 1e3)), 5, 1, 2)[0, 0]
        valid &= (dmax - dmin) < self.cfg["edge_depth_jump"] * kf.depth.clamp_min(0.1)
        if self.keyframes:  # only where the current model is empty or clearly behind
            out = self.renderer.render(kf.T_world_cam, [(self.bg, None), (self.obj, self._obj_pose(kf, False))])
            empty = out["alpha"] < self.cfg["add_alpha_th"]
            if self.cfg.get("reconstruct_object", True):
                behind = (out["depth"] > kf.depth + self.cfg["add_depth_th"]) & (out["alpha"] > 0.5)
                valid &= empty | behind
            else:
                # static scene: a surface in front of the model is something moving (a hand)
                valid &= empty
        sel = torch.zeros_like(valid)
        sel[::stride, ::stride] = True
        valid &= sel
        if not valid.any():
            return
        p_cam = self._rays[valid] * kf.depth[valid][:, None]
        rgb = kf.rgb.permute(1, 2, 0)[valid]
        Twc = kf.T_world_cam.to(self.device)
        p_world = p_cam @ Twc[:3, :3].T + Twc[:3, 3]
        T_obj_world = inv_T(self._obj_pose(kf, False)).to(self.device)
        p_obj = p_world @ T_obj_world[:3, :3].T + T_obj_world[:3, 3]
        in_box = ((p_obj >= self.bbox_min) & (p_obj <= self.bbox_max)).all(-1)
        if self.cfg.get("reconstruct_object", True):
            self.obj.add_points(p_obj[in_box], rgb[in_box], max_scale=self.cfg["max_init_scale"])
        if self.cfg["use_background"]:
            bg = ~in_box
            self.bg.add_points(p_world[bg], rgb[bg], max_scale=self.cfg["max_init_scale"] * 3)

    def _integrate_pending(self):
        with self._pending_lock:
            items, self._pending = self._pending, []
        for it in items:
            kf = self._to_kf(it)
            with self._model_lock:
                self._insert_points(kf)
                self.keyframes.append(kf)
                if len(self.keyframes) > self.xi_all.shape[0]:
                    self._grow_pose_table()

    def _grow_pose_table(self):
        old = self.xi_all
        new = torch.nn.Parameter(torch.cat([old.detach(), torch.zeros_like(old)]))
        st = self.pose_opt.state.get(old)
        self.pose_opt = torch.optim.Adam([new], lr=self.cfg["lr_pose"])
        if st:
            self.pose_opt.state[new] = {"step": st["step"],
                                        "exp_avg": torch.cat([st["exp_avg"], torch.zeros_like(old)]),
                                        "exp_avg_sq": torch.cat([st["exp_avg_sq"], torch.zeros_like(old)])}
        self.xi_all = new

    def _pick_window(self):
        n = len(self.keyframes)
        recent = list(range(max(0, n - self.cfg["window_recent"]), n))
        older = list(range(0, max(0, n - self.cfg["window_recent"])))
        extra = random.sample(older, min(len(older), self.cfg["window_random"]))
        return [self.keyframes[i] for i in recent + extra]

    def _step(self):
        cfg = self.cfg
        refine = self.iteration >= cfg["pose_refine_after"]
        lam, beta, gamma = cfg["lambda_dssim"], cfg["beta_depth"], cfg["gamma_iso"]
        window = self._pick_window()
        # isotropy regularizer once per step (it does not depend on the view)
        iso = sum((gs.scales - gs.scales.mean(-1, keepdim=True)).abs().mean()
                  for gs in (self.bg, self.obj) if len(gs))
        # All views are summed and back-propagated ONCE: with pose refinement the
        # pose gradient returns to the CPU, and one backward per view meant one GPU
        # sync per view (very slow when another process also uses the GPU).
        losses, outs = [], []
        for kf in window:
            out = self.renderer.render(kf.T_world_cam, [(self.bg, None), (self.obj, self._obj_pose(kf, refine))])
            # float masks instead of boolean indexing: no host sync, much faster
            m, dv = kf.mask_f, kf.depth_valid_f
            l1 = (out["rgb"] - kf.rgb).abs().mean(0)
            ssim = ssim_map(out["rgb"], kf.rgb, self.win)
            loss_rgb = (((1 - lam) * l1 + lam * (1 - ssim)) * m).sum() / kf.n_mask
            a = out["alpha"]
            loss_d = ((a.detach() * (out["depth"] - kf.depth).abs()
                       + 0.1 * (1 - a)) * dv).sum() / kf.n_depth  # depth + coverage
            loss = loss_rgb + beta * loss_d
            if refine:  # keep corrections small (marker pose is a good prior)
                loss = loss + cfg["pose_prior"] * self.xi_all[kf.idx].pow(2).sum()
            losses.append(loss)
            outs.append(out)
        total = torch.stack(losses).sum() / len(window)
        (total + gamma * iso).backward()
        total = total.detach()
        for out in outs:
            if out["means2d"] is not None and out["means2d"].grad is not None:
                vis = out["radii"] > 0
                for gs, (a, b) in zip((self.bg, self.obj), out["slices"]):
                    if b > a:
                        gs.accumulate_grad(out["means2d"].grad[a:b], vis[a:b])

        for gs in (self.bg, self.obj):
            if len(gs):
                gs.optimizer.step()
            gs.optimizer.zero_grad(set_to_none=True)
        if refine:
            self.pose_opt.step()
        self.pose_opt.zero_grad(set_to_none=True)
        self.iteration += 1
        if self.iteration % cfg["densify_every"] == 0:
            for gs in (self.bg, self.obj):
                gs.densify_and_prune(cfg["densify_grad_th"], cfg["prune_min_opacity"],
                                     cfg["prune_max_scale"], cfg["split_scale"])
        if cfg["opacity_reset_every"] and self.iteration % cfg["opacity_reset_every"] == 0:
            for gs in (self.bg, self.obj):
                gs.reset_opacity()
        return total  # mean loss over the window (tensor; .item() only when reporting)

    def _publish(self):
        self._snap = {"bg": self.bg.snapshot(), "obj": self.obj.snapshot(), "iteration": self.iteration}

    def run_round(self, publish=True):
        """Integrate new keyframes and run `iters_per_round` steps. False if idle."""
        self._integrate_pending()
        if not self.keyframes:
            return False
        with self._model_lock:
            for _ in range(self.cfg["iters_per_round"]):
                loss = self._step()
            if publish:
                self._publish()
        now = time.time()
        t_last, it_last = getattr(self, "_rate_mark", (now, 0))
        if now - t_last > 1.0:
            self.stats.update(iter=self.iteration, keyframes=len(self.keyframes), n_bg=len(self.bg),
                              n_obj=len(self.obj), loss=float(loss),
                              it_per_s=(self.iteration - it_last) / (now - t_last))
            t_last, it_last = now, self.iteration
        self._rate_mark = (t_last, it_last)
        return True

    def _run(self):
        while self._running:
            if not self.run_round():
                time.sleep(0.01)
            time.sleep(0.001)  # let the main thread grab the GIL


# ============================================================================ process
# Running the mapper in its own process avoids GIL contention with capture/viewer
# (measured ~2x faster than a thread on Windows). Only numpy crosses the boundary.
def _snapshot_numpy(gs):
    with torch.no_grad():
        return {k: v.cpu().numpy() for k, v in gs.snapshot().items()}


def _mapper_worker(K, W, H, cfg, in_q, out_q, publish_interval):
    import queue

    torch.set_num_threads(1)  # tiny CPU pose math; avoid OpenMP pool overhead
    m = Mapper(K, W, H, cfg)
    cmd_q = queue.Queue()

    # A Windows pipe holds about one large message: the sender blocks until it is
    # read. Drain it continuously in a thread instead of once per optimization round.
    def receiver():
        while True:
            msg = in_q.get()
            if msg[0] == "kf":
                m.add_keyframe(*msg[1])
            else:
                cmd_q.put(msg)
                if msg[0] == "stop":
                    return

    threading.Thread(target=receiver, daemon=True).start()
    last_pub = 0.0
    running = True
    while running:
        while True:
            try:
                msg = cmd_q.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "save":
                m._integrate_pending()
                m.save(msg[1])
                out_q.put(("saved", msg[1]))
            elif msg[0] == "stop":
                running = False
        if not running:
            break
        busy = m.run_round(publish=False)
        now = time.time()
        if busy and now - last_pub > publish_interval and out_q.qsize() < 2:
            corr = se3_exp(m.xi_all[m.keyframes[-1].idx].detach()).numpy()
            out_q.put(("snap", {"bg": _snapshot_numpy(m.bg), "obj": _snapshot_numpy(m.obj),
                                "stats": dict(m.stats), "corr": corr}))
            last_pub = now
        if not busy:
            time.sleep(0.005)
    out_q.put(("stopped", None))


class MapperProcess:
    """Same interface as Mapper (add_keyframe / snapshot / stats / save / stop),
    but the optimization runs in a separate process."""

    def __init__(self, K, W, H, cfg, publish_interval=0.25, device="cuda"):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.in_q, self.out_q = ctx.Queue(), ctx.Queue()
        self.device = device
        self.stats = {"iter": 0, "keyframes": 0, "n_bg": 0, "n_obj": 0, "loss": 0.0, "it_per_s": 0.0}
        self._snap, self._corr = None, np.eye(4)
        self._proc = ctx.Process(target=_mapper_worker, daemon=True,
                                 args=(np.asarray(K), W, H, cfg, self.in_q, self.out_q, publish_interval))
        self.scale = float(cfg.get("downscale", 1.0))
        self._size = (int(round(W * self.scale)), int(round(H * self.scale)))

    def start(self):
        self._proc.start()

    def add_keyframe(self, color_bgr, depth, T_world_cam, T_world_obj, loss_mask=None):
        if self.scale != 1.0:  # shrink before pickling
            import cv2

            color_bgr = cv2.resize(color_bgr, self._size, interpolation=cv2.INTER_AREA)
            if depth is not None:
                depth = cv2.resize(depth, self._size, interpolation=cv2.INTER_NEAREST)
            if loss_mask is not None:
                loss_mask = cv2.resize(loss_mask.astype(np.uint8), self._size, interpolation=cv2.INTER_NEAREST) > 0
        self.in_q.put(("kf", (color_bgr, depth, np.asarray(T_world_cam), np.asarray(T_world_obj),
                              loss_mask, True)))

    def _drain(self, want=None, timeout=0.0):
        import queue

        deadline = time.time() + timeout
        while True:
            try:
                kind, data = self.out_q.get(timeout=max(0.0, deadline - time.time())) if timeout else \
                    self.out_q.get_nowait()
            except queue.Empty:
                return False
            if kind == "snap":
                self._snap = {k: {n: torch.from_numpy(a).to(self.device) for n, a in data[k].items()}
                              for k in ("bg", "obj")}
                self.stats, self._corr = data["stats"], data["corr"]
            if want is not None and kind == want:
                return True

    def snapshot(self):
        self._drain()
        return self._snap

    def latest_object_correction(self):
        return self._corr

    def save(self, out_dir, timeout=60):
        self.in_q.put(("save", out_dir))
        return self._drain(want="saved", timeout=timeout)

    def stop(self, timeout=10):
        if self._proc.is_alive():
            self.in_q.put(("stop", None))
            self._drain(want="stopped", timeout=timeout)
            self._proc.join(timeout=5)
        if self._proc.is_alive():
            self._proc.kill()
