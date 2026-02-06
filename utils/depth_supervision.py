from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F


def calculate_alignment(disparity: Tensor, mask: Optional[Tensor]) -> Tensor:
    if disparity.ndim == 2:
        disp = disparity.unsqueeze(0)
        has_batch = False
    else:
        disp = disparity
        has_batch = True

    b, h, w = disp.shape
    flat = disp.view(b, h * w)

    if mask is None:
        mflat = torch.ones_like(flat, dtype=torch.bool)
    else:
        m = mask
        if m.ndim == 2:
            m = m.unsqueeze(0)
        mflat = m.view(b, h * w).bool()

    flat_nan = flat.clone()
    flat_nan[~mflat] = float("nan")

    q_vals = torch.tensor([0.01, 0.99], device=flat.device)
    d_minmax = torch.nanquantile(flat_nan, q_vals, dim=1)
    d_min = d_minmax[0]
    d_max = d_minmax[1]

    denom = (d_max - d_min).clamp_min(1e-6)
    norm = (flat - d_min[:, None]) / denom[:, None]
    norm[~mflat] = 0.0
    norm = norm.view(b, h, w)
    return norm if has_batch else norm.squeeze(0)


def render_disparity_from_depth(render_depth: Tensor) -> Tensor:
    q02 = torch.quantile(render_depth, 0.02)
    return 1.0 / (1.0 + (render_depth - q02).clamp(min=0))


def depth_l1_loss(render_depth: Tensor, target_disparity: Tensor, mask: Optional[Tensor]):
    render_disp = render_disparity_from_depth(render_depth)
    render_true = calculate_alignment(render_disp, mask)
    target_true = calculate_alignment(target_disparity, mask)
    return (render_true - target_true).abs().mean()


def depth_ssim_loss(render_depth: Tensor, target_disparity: Tensor, mask: Optional[Tensor], ssim_fn):
    render_disp = render_disparity_from_depth(render_depth)
    if mask is not None:
        render_disp = render_disp * mask.float()
        target_disparity = target_disparity * mask.float()
    return 1.0 - ssim_fn(
        render_disp[None, ...],
        target_disparity[None, ...],
    )


def depth_consistency_loss(render_depth: Tensor, median_depth: Tensor, mask: Optional[Tensor]):
    if mask is not None:
        render_depth = render_depth * mask.float()
        median_depth = median_depth * mask.float()
    return (render_depth - median_depth).pow(2).mean()


def normal_cosine_loss(normal_a: Tensor, normal_b: Tensor, mask: Optional[Tensor]):
    normal_a = F.normalize(normal_a, dim=0, eps=1e-8)
    normal_b = F.normalize(normal_b, dim=0, eps=1e-8)
    normal_a = torch.nan_to_num(normal_a, nan=0.0, posinf=0.0, neginf=0.0)
    normal_b = torch.nan_to_num(normal_b, nan=0.0, posinf=0.0, neginf=0.0)
    cos = (normal_a * normal_b).sum(dim=0)
    cos = torch.nan_to_num(cos, nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        return ((1 - cos)[None] * mask).mean()
    return (1 - cos).mean()


def normal_smooth_loss(normals: Tensor):
    normals = F.normalize(normals, dim=0, eps=1e-8)
    normals = torch.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
    h_grad = torch.abs(normals[:, 1:, :] - normals[:, :-1, :])
    w_grad = torch.abs(normals[:, :, 1:] - normals[:, :, :-1])
    return h_grad.mean() + w_grad.mean()
