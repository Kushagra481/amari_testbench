"""Training objectives, ported unchanged from the project notebook (section 6)."""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F

from .model import CLEAR


def grid_points(hw, stride, device):
    H, W = hw
    ys = torch.arange(H // stride, device=device) * stride + (stride - 1) / 2
    xs = torch.arange(W // stride, device=device) * stride + (stride - 1) / 2
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], 1).float()  # (N, 2) as (x, y)


def warp_points(pts, Hm):
    ph = torch.cat([pts, torch.ones_like(pts[:, :1])], 1) @ Hm.T
    z = ph[:, 2:3]
    z = torch.where(z.abs() < 1e-8, torch.full_like(z, 1e-8), z)
    return ph[:, :2] / z


def sample_map(m, pts, hw):
    """Bilinearly sample a (C,h,w) map at image-pixel coordinates (N,2) -> (N,C)."""
    H, W = hw
    g = torch.stack([(2 * pts[:, 0] + 1) / W - 1, (2 * pts[:, 1] + 1) / H - 1], 1).view(1, 1, -1, 2)
    return F.grid_sample(m[None].float(), g, mode="bilinear", align_corners=False)[0, :, 0].T


def inside(pts, hw, margin=0.0):
    H, W = hw
    return (
        (pts[:, 0] >= margin)
        & (pts[:, 0] <= W - 1 - margin)
        & (pts[:, 1] >= margin)
        & (pts[:, 1] <= H - 1 - margin)
    )


def bce(p, t, eps=1e-6):
    p = p.float().clamp(eps, 1 - eps)
    return -(t * p.log() + (1 - t) * (1 - p).log()).mean()


def dense_pair(dA, dB, Hm, validB, cfg, K=None):
    """InfoNCE between descriptors at GT correspondences; also returns per-point correctness
    of a nearest-neighbour search over the full map B (the target for the reliability heads)."""
    hw, s = cfg.image_hw, cfg.stride
    pa = grid_points(hw, s, dA.device)
    pb = warp_points(pa, Hm)
    ok = inside(pb, hw, s / 2)
    if ok.any():
        vb = sample_map(validB[None], pb[ok], hw)[:, 0] > 0.5
        ok[ok.clone()] = vb
    pa, pb = pa[ok], pb[ok]
    if pa.shape[0] < 16:
        return None
    K = K or cfg.dense_points
    if pa.shape[0] > K:
        sel = torch.randperm(pa.shape[0], device=pa.device)[:K]
        pa, pb = pa[sel], pb[sel]
    fa = F.normalize(sample_map(dA, pa, hw), dim=1)
    fb = F.normalize(sample_map(dB, pb, hw), dim=1)
    logits = fa @ fb.T / cfg.tau_dense
    tgt = torch.arange(len(pa), device=pa.device)
    loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
    with torch.no_grad():
        nn_idx = (fa @ dB.flatten(1).float()).argmax(1)
        cells = grid_points(hw, s, dA.device)[nn_idx]
        correct = ((cells - pb).norm(dim=1) <= cfg.match_px).float()
    return loss, pa, pb, correct


def global_infonce(ga, gr, seq, tau):
    logits = ga.float() @ gr.float().T / tau
    eye = torch.eye(len(ga), dtype=torch.bool, device=ga.device)
    same_seq = (seq[:, None] == seq[None, :]) & ~eye  # nearby frames are not true negatives
    logits = logits.masked_fill(same_seq, -1e4)
    tgt = torch.arange(len(ga), device=ga.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))


def compute_losses(o, b, cfg):
    n = b["A"].shape[0]
    hw, dev = cfg.image_hw, b["A"].device
    dA, dA2, dR, dRs = o["desc"].split(n)
    gA, _, gR, _ = o["global_"].split(n)
    geo = o["geometry"].float().split(n)
    app = o["appearance"].float().split(n)
    tmp = o["temporal"].float().split(n)
    cond = o["condition"].float().split(n)
    L = defaultdict(list)
    acc_real, acc_syn = [], []
    for i in range(n):
        r = dense_pair(dA[i], dA2[i], b["HA"][i], b["vA2"][i], cfg)
        if r is not None:
            loss, pa, pb, corr = r
            L["dense_real"].append(loss)
            L["rel"].append(bce(sample_map(geo[0][i], pa, hw)[:, 0], corr))
            L["rel"].append(bce(sample_map(geo[1][i], pb, hw)[:, 0], corr))
            acc_real.append(corr.mean())
        r = dense_pair(dR[i], dRs[i], b["HR"][i], b["vRs"][i], cfg)
        if r is not None:
            loss, pa, pb, corr = r
            L["dense_syn"].append(loss)
            L["rel"].append(bce(sample_map(geo[2][i], pa, hw)[:, 0], corr))
            L["rel"].append(bce(sample_map(geo[3][i], pb, hw)[:, 0], corr))
            L["rel"].append(bce(sample_map(app[3][i], pb, hw)[:, 0], corr))
            not_transient = 1 - sample_map(b["trans"][i], pb, hw)[:, 0].clamp(0, 1)
            L["rel"].append(bce(sample_map(tmp[3][i], pb, hw)[:, 0], not_transient))
            acc_syn.append(corr.mean())
    out = {k: torch.stack(v).mean() for k, v in L.items()}
    m = b["has_adv"] > 0.5
    if m.sum() >= 2:
        out["global"] = global_infonce(gA[m], gR[m], b["seq"][m], cfg.tau_global)
    s = cfg.stride
    tgt = F.avg_pool2d(b["cond"], s)
    valid = (F.avg_pool2d(b["vRs"][:, None], s) > 0.99).float()
    out["cond"] = ((cond[3] - tgt).abs() * valid).sum() / valid.sum().clamp(min=1)
    labels = torch.cat([b["w"], b["w"], torch.full_like(b["w"], CLEAR), b["s"]])
    out["router"] = F.cross_entropy(o["router_logits"].float(), labels)
    w = dict(
        dense_real=cfg.w_dense,
        dense_syn=cfg.w_dense,
        rel=cfg.w_rel,
        global_=cfg.w_global,
        cond=cfg.w_cond,
        router=cfg.w_router,
    )
    total = sum(w["global_" if k == "global" else k] * v for k, v in out.items())
    logs = {k: float(v.detach()) for k, v in out.items()}
    logs["match_acc_real"] = float(torch.stack(acc_real).mean()) if acc_real else float("nan")
    logs["match_acc_syn"] = float(torch.stack(acc_syn).mean()) if acc_syn else float("nan")
    return total, logs
