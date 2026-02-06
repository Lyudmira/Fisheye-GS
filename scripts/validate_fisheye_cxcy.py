import math
import os
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
submodule_root = os.path.join(repo_root, "submodules", "fisheye_gs_rasterizer")
sys.path.insert(0, submodule_root)

import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def render_single(cx, cy, *, is_fisheye=True, width=128, height=64):
    device = torch.device("cuda")
    bg = torch.zeros(3, device=device)

    tanfovx = 1.0
    tanfovy = 1.0

    viewmatrix = torch.eye(4, device=device)
    projmatrix = torch.eye(4, device=device)
    campos = torch.zeros(3, device=device)

    settings = GaussianRasterizationSettings(
        image_height=int(height),
        image_width=int(width),
        cx=float(cx),
        cy=float(cy),
        tanfovx=float(tanfovx),
        tanfovy=float(tanfovy),
        bg=bg,
        scale_modifier=1.0,
        viewmatrix=viewmatrix,
        projmatrix=projmatrix,
        sh_degree=0,
        campos=campos,
        is_fisheye=bool(is_fisheye),
        prefiltered=False,
        debug=False,
    )

    rasterizer = GaussianRasterizer(raster_settings=settings)

    means3D = torch.tensor([[0.0, 0.0, 1.0]], device=device, requires_grad=True)
    means2D = torch.zeros_like(means3D, requires_grad=True)
    opacities = torch.tensor([[1.0]], device=device)
    scales = torch.tensor([[0.01, 0.01, 0.01]], device=device)
    rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    colors_precomp = torch.tensor([[1.0, 1.0, 1.0]], device=device)

    rendered, radii = rasterizer(
        means3D=means3D,
        means2D=means2D,
        opacities=opacities,
        shs=None,
        colors_precomp=colors_precomp,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
    )

    loss = rendered.sum()
    loss.backward()

    img = rendered.detach()
    intensity = img.sum(dim=0)
    flat_idx = torch.argmax(intensity).item()
    y = flat_idx // width
    x = flat_idx % width
    return x, y, radii.detach(), means3D.grad.detach()


def assert_close_pixel(x, y, cx, cy, width, height, tol=1.5):
    # ndc2Pix mapping implies center at (cx - 0.5, cy - 0.5)
    exp_x = cx - 0.5
    exp_y = cy - 0.5
    ok = abs(x - exp_x) <= tol and abs(y - exp_y) <= tol
    return ok, (exp_x, exp_y)


def main():
    if not torch.cuda.is_available():
        print("CUDA not available; cannot validate rasterizer.")
        return 1

    width, height = 128, 64
    cx0, cy0 = width / 2.0, height / 2.0
    dx, dy = 13.0, -7.0
    cx1, cy1 = cx0 + dx, cy0 + dy

    # Fisheye center case
    x0, y0, radii0, grad0 = render_single(cx0, cy0, is_fisheye=True, width=width, height=height)
    ok0, exp0 = assert_close_pixel(x0, y0, cx0, cy0, width, height)

    # Fisheye shifted case
    x1, y1, radii1, grad1 = render_single(cx1, cy1, is_fisheye=True, width=width, height=height)
    ok1, exp1 = assert_close_pixel(x1, y1, cx1, cy1, width, height)

    # Pinhole smoke (ensures new signature didn't break)
    x2, y2, radii2, grad2 = render_single(cx0, cy0, is_fisheye=False, width=width, height=height)

    print("FISHEYE center:  got=({}, {}) expected~({:.2f}, {:.2f}) ok={}".format(x0, y0, exp0[0], exp0[1], ok0))
    print("FISHEYE shifted: got=({}, {}) expected~({:.2f}, {:.2f}) ok={}".format(x1, y1, exp1[0], exp1[1], ok1))
    print("PINHOLE smoke:   got=({}, {}) radii={}".format(x2, y2, int(radii2[0].item())))

    # Gradient sanity
    grad_ok = torch.isfinite(grad0).all().item() and torch.isfinite(grad1).all().item()
    print("Gradients finite: {}".format(bool(grad_ok)))

    if not (ok0 and ok1 and grad_ok):
        print("Validation FAILED")
        return 2
    print("Validation PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
