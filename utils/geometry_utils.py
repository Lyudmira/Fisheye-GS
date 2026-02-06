import math
import torch


def _get_intrinsics(view):
    W, H = view.image_width, view.image_height
    if hasattr(view, "fx"):
        fx = view.fx
        fy = view.fy
        cx = view.cx
        cy = view.cy
    else:
        fx = W / (2 * math.tan(view.FoVx / 2.0))
        fy = H / (2 * math.tan(view.FoVy / 2.0))
        cx = W / 2.0
        cy = H / 2.0
    return fx, fy, cx, cy


def depths_to_points(view, depthmap1, depthmap2=None):
    W, H = view.image_width, view.image_height
    fx, fy, cx, cy = _get_intrinsics(view)
    device = depthmap1.device

    intrins_inv = torch.tensor(
        [[1 / fx, 0.0, -cx / fx],
         [0.0, 1 / fy, -cy / fy],
         [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )

    grid_x, grid_y = torch.meshgrid(
        torch.arange(W, device=device) + 0.5,
        torch.arange(H, device=device) + 0.5,
        indexing="xy",
    )
    ones = torch.ones_like(grid_x)
    pix = torch.stack([grid_x, grid_y, ones], dim=0)  # (3, H, W)
    cam_dir = intrins_inv @ pix.reshape(3, -1)
    cam_dir = cam_dir.reshape(3, H, W)

    def _depth_to_points(d):
        if d.ndim == 3:
            d = d[0]
        return cam_dir * d

    points1 = _depth_to_points(depthmap1)
    if depthmap2 is None:
        return points1
    points2 = _depth_to_points(depthmap2)
    return points1, points2


def point_to_normal(points1, points2=None):
    points = points1[None] if points2 is None else torch.stack([points1, points2], dim=0)
    output = torch.zeros_like(points)
    dx = points[..., 2:, 1:-1] - points[..., :-2, 1:-1]
    dy = points[..., 1:-1, 2:] - points[..., 1:-1, :-2]
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=1), dim=1)
    output[..., 1:-1, 1:-1] = normal_map
    return output[0] if points2 is None else output


def depth_to_normal(view, depth1, depth2=None):
    points = depths_to_points(view, depth1, depth2)
    points = points[None] if depth2 is None else points
    return point_to_normal(*points)
