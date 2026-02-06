import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image

# Ensure we load the local compiled rasterizer first.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SUBMODULE_ROOT = os.path.join(REPO_ROOT, "submodules", "fisheye_gs_rasterizer")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SUBMODULE_ROOT)

import torch
from scene.cameras import Camera
from utils.camera_utils import cameraList_from_camInfos
from utils.graphics_utils import BasicPointCloud
from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.graphics_utils import getWorld2View2


@dataclass
class DummyArgs:
    source_path: str
    images: str
    colmaps: str
    eval: bool
    depths: str = ""
    normals: str = ""


@dataclass
class SceneArgs:
    source_path: str
    images: str
    colmaps: str
    model_path: str
    white_background: bool
    camera_model: str
    dataset: str
    resolution: int
    data_device: str
    keep_cam_data_on_cpu: bool
    eval: bool
    depths: str
    normals: str
    sh_degree: int = 3


@dataclass
class PipeArgs:
    convert_SHs_python: bool = False
    compute_cov3D_python: bool = False
    debug: bool = False


def ndc_to_pix(v, size):
    return ((v + 1.0) * size - 1.0) * 0.5


def project_fisheye(points_world, cam_info, fx, fy, cx, cy, width, height):
    # World -> view
    W2V = getWorld2View2(cam_info.R, cam_info.T)
    pts_h = np.concatenate([points_world, np.ones((points_world.shape[0], 1))], axis=1)
    pts_view = (pts_h @ W2V.T)[:, :3]

    x = pts_view[:, 0]
    y = pts_view[:, 1]
    z = pts_view[:, 2]
    # match CUDA near-plane
    valid = z > 0.2
    x = x[valid]
    y = y[valid]
    z = z[valid]

    xy_len = np.sqrt(x * x + y * y) + 1e-6
    theta = np.arctan2(xy_len, z + 1e-7)
    # match CUDA fisheye FOV clamp
    fov_limit = 3.14 * 0.403
    ok = np.abs(theta) <= fov_limit
    x = x[ok]
    y = y[ok]
    xy_len = xy_len[ok]
    theta = theta[ok]

    p_proj_x = 2.0 * x * fx * theta / (xy_len * width)
    p_proj_y = 2.0 * y * fy * theta / (xy_len * height)

    shift_x = (2.0 * cx - width) / width
    shift_y = (2.0 * cy - height) / height
    p_proj_x = p_proj_x + shift_x
    p_proj_y = p_proj_y + shift_y

    pix_x = ndc_to_pix(p_proj_x, width)
    pix_y = ndc_to_pix(p_proj_y, height)

    in_img = (pix_x >= 0) & (pix_x < width) & (pix_y >= 0) & (pix_y < height)
    pix_x = pix_x[in_img]
    pix_y = pix_y[in_img]
    return pix_x, pix_y


def draw_points(img_np, xs, ys, color):
    h, w = img_np.shape[0], img_np.shape[1]
    for x, y in zip(xs.astype(np.int32), ys.astype(np.int32)):
        if 0 <= x < w and 0 <= y < h:
            x0 = max(0, x - 1)
            y0 = max(0, y - 1)
            x1 = min(w - 1, x + 1)
            y1 = min(h - 1, y + 1)
            img_np[y0:y1 + 1, x0:x1 + 1] = color


def save_image(path, img_np):
    Image.fromarray(img_np).save(path)


def select_views(cam_infos, num_views):
    if len(cam_infos) <= num_views:
        return cam_infos
    idxs = np.linspace(0, len(cam_infos) - 1, num_views, dtype=int)
    return [cam_infos[i] for i in idxs]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_path", default="/data/mia/Fisheye-GS/input/water2")
    parser.add_argument("--images", default="images")
    parser.add_argument("--colmaps", default="sparse/0")
    parser.add_argument("--camera_model", default="FISHEYE")
    parser.add_argument("--num_views", type=int, default=6)
    parser.add_argument("--max_points", type=int, default=50000)
    parser.add_argument("--points_per_view", type=int, default=5000)
    parser.add_argument("--max_gaussians", type=int, default=20000)
    parser.add_argument("--resolution", type=int, default=1)
    parser.add_argument("--out_dir", default="/data/mia/Fisheye-GS/output/preflight_water2")
    parser.add_argument("--render", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)

    # Resolve base path so that Scene.dataset_selector can find sparse/0
    base_path = args.source_path
    colmaps_rel = args.colmaps
    images_rel = args.images
    if not os.path.exists(os.path.join(base_path, "sparse", "0")):
        colmap_root = os.path.join(base_path, "colmap")
        if os.path.exists(os.path.join(colmap_root, "sparse", "0")):
            base_path = colmap_root
            if colmaps_rel.startswith("colmap/"):
                colmaps_rel = colmaps_rel[len("colmap/"):]
            if images_rel.startswith("colmap/"):
                images_rel = images_rel[len("colmap/"):]

    # Load colmap scene info (for points and cam infos)
    dummy = DummyArgs(
        source_path=base_path,
        images=images_rel,
        colmaps=colmaps_rel,
        eval=False,
    )
    scene_info = readColmapSceneInfo(dummy)
    cam_infos = scene_info.train_cameras
    points = scene_info.point_cloud.points if scene_info.point_cloud is not None else None
    if points is None:
        print("No point cloud found; aborting.")
        return 1
    if len(points) > args.max_points:
        sel = np.random.choice(len(points), args.max_points, replace=False)
        points = points[sel]

    # Build lightweight cameras (only selected views)
    scene_args = SceneArgs(
        source_path=base_path,
        images=images_rel,
        colmaps=colmaps_rel,
        model_path=args.out_dir,
        white_background=False,
        camera_model=args.camera_model,
        dataset="COLMAP",
        resolution=args.resolution,
        data_device="cuda",
        keep_cam_data_on_cpu=True,
        eval=False,
        depths="",
        normals="",
        sh_degree=3,
    )
    pipe = PipeArgs()
    selected = select_views(cam_infos, args.num_views)
    views = cameraList_from_camInfos(selected, 1.0, scene_args)
    view_by_name = {v.image_name: v for v in views}

    gaussians = None
    if args.render:
        pcd = scene_info.point_cloud
        if pcd is None:
            print("No point cloud found; skip render.")
            args.render = False
        else:
            num = min(args.max_gaussians, len(pcd.points))
            sel = np.random.choice(len(pcd.points), num, replace=False)
            sub_pcd = BasicPointCloud(
                points=pcd.points[sel],
                colors=pcd.colors[sel],
                normals=pcd.normals[sel],
            )
            gaussians = GaussianModel(scene_args.sh_degree)
            gaussians.create_from_pcd(sub_pcd, spatial_lr_scale=1.0)

    for idx, cam_info in enumerate(selected):
        view = view_by_name.get(cam_info.image_name, None)
        if view is None:
            continue

        out_dir = os.path.join(args.out_dir, f"view_{idx:02d}_{cam_info.image_name}")
        os.makedirs(out_dir, exist_ok=True)

        # Prepare GT image (resized by loadCam)
        gt = (view.original_image[:3].detach().cpu().numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
        save_image(os.path.join(out_dir, "gt.png"), gt)

        W, H = view.image_width, view.image_height
        fx, fy, cx, cy = view.fx, view.fy, view.cx, view.cy

        # Sample points for overlay
        if len(points) > args.points_per_view:
            sel = np.random.choice(len(points), args.points_per_view, replace=False)
            pts = points[sel]
        else:
            pts = points

        # Corrected cx/cy projection
        px, py = project_fisheye(pts, cam_info, fx, fy, cx, cy, W, H)
        # Centered projection for comparison
        px0, py0 = project_fisheye(pts, cam_info, fx, fy, W / 2.0, H / 2.0, W, H)

        overlay_corr = gt.copy()
        overlay_cent = gt.copy()
        overlay_both = gt.copy()
        draw_points(overlay_corr, px, py, color=(255, 0, 0))
        draw_points(overlay_cent, px0, py0, color=(0, 128, 255))
        draw_points(overlay_both, px, py, color=(255, 0, 0))
        draw_points(overlay_both, px0, py0, color=(0, 128, 255))

        save_image(os.path.join(out_dir, "overlay_corrected.png"), overlay_corr)
        save_image(os.path.join(out_dir, "overlay_center.png"), overlay_cent)
        save_image(os.path.join(out_dir, "overlay_both.png"), overlay_both)

        # Render (optional)
        if args.render and gaussians is not None:
            bg = torch.zeros(3, device="cuda")
            try:
                with torch.no_grad():
                    out = render(view, gaussians, pipe, bg, is_fisheye=(args.camera_model == "FISHEYE"))
                    render_img = out["render"].detach().cpu().numpy().transpose(1, 2, 0)
                    render_img = (render_img * 255.0).clip(0, 255).astype(np.uint8)
                    save_image(os.path.join(out_dir, "render.png"), render_img)
                    err = np.abs(render_img.astype(np.int32) - gt.astype(np.int32)).clip(0, 255).astype(np.uint8)
                    save_image(os.path.join(out_dir, "error.png"), err)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print("[WARN] OOM during render; skip render outputs.")
                    torch.cuda.empty_cache()
                else:
                    raise

        # Log simple stats
        with open(os.path.join(out_dir, "stats.txt"), "w") as f:
            f.write(f"points_in_img_corrected={len(px)}\n")
            f.write(f"points_in_img_centered={len(px0)}\n")
            f.write(f"fx={fx:.3f} fy={fy:.3f} cx={cx:.3f} cy={cy:.3f}\n")

    print("Done. Outputs in:", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
