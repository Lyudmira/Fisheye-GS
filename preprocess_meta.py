import json
import os
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def _parse_k_from_meta(intrinsics):
    camera_type = intrinsics.get("camera_type", "")
    if camera_type != "OpenCVFisheye":
        raise ValueError(
            f"Unsupported camera_type={camera_type}. Only OpenCVFisheye is supported."
        )

    k = intrinsics["camera_matrix"]
    d = intrinsics.get("distortion_coeffs", None)
    if d is None or len(d) < 4:
        raise ValueError("OpenCVFisheye requires 4 distortion coeffs [k1,k2,k3,k4].")

    fx = float(k[0])
    fy = float(k[4])
    cx = float(k[2])
    cy = float(k[5])
    width = int(intrinsics["width"])
    height = int(intrinsics["height"])
    d = [float(d[0]), float(d[1]), float(d[2]), float(d[3])]
    return fx, fy, cx, cy, width, height, d


def _build_real_to_ideal_map(width, height, k_src, d_src, k_dst):
    fx_s, fy_s, cx_s, cy_s = k_src
    fx_d, fy_d, cx_d, cy_d = k_dst
    k1, k2, k3, k4 = d_src

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")

    # Output pixel -> ideal fisheye normalized angle-plane coordinates.
    a = (grid_x - cx_d) / fx_d
    b = (grid_y - cy_d) / fy_d
    theta = np.sqrt(a * a + b * b)

    theta2 = theta * theta
    theta4 = theta2 * theta2
    theta6 = theta4 * theta2
    theta8 = theta4 * theta4
    theta_d = theta * (1.0 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8)

    scale = np.ones_like(theta, dtype=np.float32)
    valid = theta > 1e-8
    scale[valid] = theta_d[valid] / theta[valid]

    # Ideal coord -> distorted coord in source image.
    xd = a * scale
    yd = b * scale
    mapx = fx_s * xd + cx_s
    mapy = fy_s * yd + cy_s

    return mapx.astype(np.float32), mapy.astype(np.float32)


def _load_meta(meta_path):
    with open(meta_path, "r") as f:
        return json.load(f)


def _iter_image_records(meta):
    seen = set()
    for frame in meta.get("data", []):
        img_map = frame.get("imgName", {})
        for cam_name, rel_path in img_map.items():
            key = (cam_name, rel_path)
            if key in seen:
                continue
            seen.add(key)
            yield cam_name, rel_path


def _prepare_camera_maps(meta, principal_mode, focal_scale):
    cam_maps = {}
    updated_calib = {}

    for cam_name, cam_cfg in meta.get("calibrationInfo", {}).items():
        intr = cam_cfg.get("intrinsics", {})
        fx, fy, cx, cy, width, height, d = _parse_k_from_meta(intr)

        if principal_mode == "center":
            cx_new = width * 0.5
            cy_new = height * 0.5
        elif principal_mode == "keep":
            cx_new = cx
            cy_new = cy
        else:
            raise ValueError(f"Unknown principal_mode={principal_mode}")

        fx_new = fx * focal_scale
        fy_new = fy * focal_scale

        k_src = (fx, fy, cx, cy)
        k_dst = (fx_new, fy_new, cx_new, cy_new)
        mapx, mapy = _build_real_to_ideal_map(width, height, k_src, d, k_dst)
        cam_maps[cam_name] = (mapx, mapy, width, height)

        new_cfg = json.loads(json.dumps(cam_cfg))
        new_cfg["intrinsics"]["camera_matrix"] = [
            fx_new,
            0.0,
            cx_new,
            0.0,
            fy_new,
            cy_new,
            0.0,
            0.0,
            1.0,
        ]
        new_cfg["intrinsics"]["distortion_coeffs"] = [0.0, 0.0, 0.0, 0.0]
        updated_calib[cam_name] = new_cfg

    return cam_maps, updated_calib


def _remap_images(meta, image_root, output_root, cam_maps, border_mode, max_images, jpeg_quality):
    if border_mode == "reflect101":
        cv_border = cv2.BORDER_REFLECT_101
    elif border_mode == "constant":
        cv_border = cv2.BORDER_CONSTANT
    else:
        raise ValueError(f"Unknown border_mode={border_mode}")

    image_root = Path(image_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    records = list(_iter_image_records(meta))
    if max_images > 0:
        records = records[:max_images]

    missing = 0
    processed = 0
    for cam_name, rel_path in tqdm(records, desc="remap_images"):
        if cam_name not in cam_maps:
            continue
        src = image_root / rel_path
        if not src.exists():
            missing += 1
            continue

        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            missing += 1
            continue

        mapx, mapy, width, height = cam_maps[cam_name]
        if img.shape[1] != width or img.shape[0] != height:
            raise ValueError(
                f"Image size mismatch for {src}: got {img.shape[1]}x{img.shape[0]}, expected {width}x{height}"
            )

        remapped = cv2.remap(
            img,
            mapx,
            mapy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv_border,
        )

        dst = output_root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        ext = dst.suffix.lower()
        if ext in [".jpg", ".jpeg"]:
            cv2.imwrite(
                str(dst),
                remapped,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
            )
        else:
            cv2.imwrite(str(dst), remapped)
        processed += 1

    return processed, missing, len(records)


def main():
    parser = ArgumentParser(description="Preprocess meta.json fisheye images into ideal-fisheye images.")
    parser.add_argument("--meta_json", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument(
        "--output_meta",
        type=str,
        default="",
        help="Output meta path. Default: <output_root>/meta_ideal.json",
    )
    parser.add_argument(
        "--principal_mode",
        type=str,
        choices=["keep", "center"],
        default="keep",
        help="How to set principal point in output ideal camera.",
    )
    parser.add_argument(
        "--focal_scale",
        type=float,
        default=1.0,
        help="Scale applied to fx/fy in output ideal camera.",
    )
    parser.add_argument(
        "--border_mode",
        type=str,
        choices=["reflect101", "constant"],
        default="reflect101",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=-1,
        help="For debugging. -1 means process all images.",
    )
    parser.add_argument(
        "--jpeg_quality",
        type=int,
        default=100,
        help="JPEG quality used when writing .jpg/.jpeg outputs.",
    )
    args = parser.parse_args()

    meta = _load_meta(args.meta_json)
    cam_maps, updated_calib = _prepare_camera_maps(
        meta=meta,
        principal_mode=args.principal_mode,
        focal_scale=args.focal_scale,
    )

    processed, missing, total = _remap_images(
        meta=meta,
        image_root=args.image_root,
        output_root=args.output_root,
        cam_maps=cam_maps,
        border_mode=args.border_mode,
        max_images=args.max_images,
        jpeg_quality=args.jpeg_quality,
    )

    meta_out = json.loads(json.dumps(meta))
    meta_out["calibrationInfo"] = updated_calib
    meta_out["preprocess"] = {
        "type": "ideal_fisheye_from_opencv_fisheye",
        "principal_mode": args.principal_mode,
        "focal_scale": args.focal_scale,
        "border_mode": args.border_mode,
        "jpeg_quality": args.jpeg_quality,
        "source_meta_json": os.path.abspath(args.meta_json),
        "source_image_root": os.path.abspath(args.image_root),
    }

    output_meta = args.output_meta
    if not output_meta:
        output_meta = str(Path(args.output_root) / "meta_ideal.json")
    Path(output_meta).parent.mkdir(parents=True, exist_ok=True)
    with open(output_meta, "w") as f:
        json.dump(meta_out, f, indent=2)

    print(f"processed={processed} missing={missing} total_records={total}")
    print(f"output_images={args.output_root}")
    print(f"output_meta={output_meta}")


if __name__ == "__main__":
    main()
