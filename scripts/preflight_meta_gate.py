#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def _check(cond, ok_msg, fail_msg, errors):
    if cond:
        print(f"[PASS] {ok_msg}")
        return True
    print(f"[FAIL] {fail_msg}")
    errors.append(fail_msg)
    return False


def _load_meta(meta_json):
    with open(meta_json, "r") as f:
        return json.load(f)


def _sample_indices(n, max_samples):
    if n <= 0:
        return []
    if max_samples <= 0 or max_samples >= n:
        return list(range(n))
    return sorted(set(np.linspace(0, n - 1, max_samples, dtype=np.int64).tolist()))


def _parse_intrinsics(meta):
    calib = meta.get("calibrationInfo", {})
    parsed = {}
    for cam_name, cam_cfg in calib.items():
        intr = cam_cfg.get("intrinsics", {})
        K = intr.get("camera_matrix", [])
        D = intr.get("distortion_coeffs", [])
        w = int(intr.get("width", 0))
        h = int(intr.get("height", 0))
        parsed[cam_name] = {
            "K": K,
            "D": D,
            "w": w,
            "h": h,
            "camera_type": intr.get("camera_type", ""),
        }
    return parsed


def _collect_records(meta):
    out = []
    frames = meta.get("data", [])
    for fi, frame in enumerate(frames):
        img_map = frame.get("imgName", {})
        w2c_map = frame.get("worldTcam", {})
        for cam_name, rel_path in img_map.items():
            out.append((fi, cam_name, rel_path, w2c_map.get(cam_name)))
    return out


def _check_env(errors):
    pyvenv = Path(sys.prefix) / "pyvenv.cfg"
    if pyvenv.exists():
        txt = pyvenv.read_text(encoding="utf-8", errors="ignore")
        bad = "home = /usr/bin" in txt
        _check(
            not bad,
            f"pyvenv.cfg looks sane at {pyvenv}",
            f"pyvenv.cfg is suspicious (home=/usr/bin): {pyvenv}",
            errors,
        )
    else:
        print("[PASS] no pyvenv.cfg override in current conda env")


def _check_rasterizer(repo_root, errors):
    submodule_root = repo_root / "submodules" / "fisheye_gs_rasterizer"
    _check(
        submodule_root.is_dir(),
        f"rasterizer submodule exists: {submodule_root}",
        f"missing rasterizer submodule: {submodule_root}",
        errors,
    )
    if not submodule_root.is_dir():
        return

    sys.path.insert(0, str(submodule_root))
    try:
        from diff_gaussian_rasterization import GaussianRasterizationSettings

        fields = tuple(getattr(GaussianRasterizationSettings, "_fields", ()))
        _check(
            ("cx" in fields and "cy" in fields),
            f"GaussianRasterizationSettings has cx/cy fields: {fields}",
            f"GaussianRasterizationSettings missing cx/cy fields: {fields}",
            errors,
        )
    except Exception as e:
        _check(False, "", f"failed to import rasterizer: {e}", errors)


def _check_meta_and_images(meta, image_root, require_zero_distortion, sample_images, errors):
    intr_map = _parse_intrinsics(meta)
    _check(
        len(intr_map) > 0,
        f"meta has calibrationInfo entries: {len(intr_map)}",
        "meta has empty calibrationInfo",
        errors,
    )

    bad_intr = 0
    bad_dist = 0
    for cam_name, intr in intr_map.items():
        K = intr["K"]
        D = intr["D"]
        w = intr["w"]
        h = intr["h"]
        if len(K) != 9 or w <= 0 or h <= 0:
            bad_intr += 1
            continue
        fx, fy, cx, cy = float(K[0]), float(K[4]), float(K[2]), float(K[5])
        if not (fx > 0 and fy > 0):
            bad_intr += 1
        if require_zero_distortion:
            if len(D) < 4 or any(abs(float(v)) > 1e-8 for v in D[:4]):
                bad_dist += 1
        else:
            if len(D) < 4:
                bad_dist += 1
        if not (0.0 <= cx <= w and 0.0 <= cy <= h):
            print(
                f"[WARN] principal point out of image bounds for {cam_name}: "
                f"cx={cx:.3f}, cy={cy:.3f}, w={w}, h={h}"
            )

    _check(
        bad_intr == 0,
        "all camera intrinsics are valid",
        f"invalid intrinsics found in {bad_intr} cameras",
        errors,
    )
    _check(
        bad_dist == 0,
        "distortion coeff checks passed",
        f"distortion checks failed in {bad_dist} cameras",
        errors,
    )

    records = _collect_records(meta)
    _check(
        len(records) > 0,
        f"meta has image records: {len(records)}",
        "meta has no image records",
        errors,
    )
    if len(records) == 0:
        return

    sample_idx = _sample_indices(len(records), sample_images)
    missing = 0
    bad_pose = 0
    bad_size = 0
    bad_read = 0
    for i in sample_idx:
        _, cam_name, rel_path, w2c = records[i]
        if not isinstance(w2c, dict):
            bad_pose += 1
        else:
            for k in ("qw", "qx", "qy", "qz", "px", "py", "pz"):
                if k not in w2c:
                    bad_pose += 1
                    break

        img_path = image_root / rel_path
        if not img_path.exists():
            missing += 1
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            bad_read += 1
            continue

        intr = intr_map.get(cam_name)
        if intr is not None:
            if img.shape[1] != intr["w"] or img.shape[0] != intr["h"]:
                bad_size += 1

    _check(
        missing == 0,
        f"sampled images exist ({len(sample_idx)} checked)",
        f"missing images in sample: {missing}/{len(sample_idx)}",
        errors,
    )
    _check(
        bad_read == 0,
        "all sampled images are readable by OpenCV",
        f"unreadable images in sample: {bad_read}/{len(sample_idx)}",
        errors,
    )
    _check(
        bad_size == 0,
        "sampled image sizes match calibration intrinsics",
        f"sampled image size mismatch: {bad_size}/{len(sample_idx)}",
        errors,
    )
    _check(
        bad_pose == 0,
        "sampled worldTcam entries are complete",
        f"sampled worldTcam malformed/missing: {bad_pose}/{len(sample_idx)}",
        errors,
    )


def _check_meta_ply(meta_ply, errors):
    if not meta_ply:
        print("[WARN] --meta_ply not provided, skip PLY existence check")
        return
    p = Path(meta_ply)
    _check(
        p.exists() and p.is_file() and p.stat().st_size > 0,
        f"meta_ply exists and non-empty: {p}",
        f"meta_ply missing/empty: {p}",
        errors,
    )


def _cuda_smoke(repo_root, errors):
    cmd = [sys.executable, str(repo_root / "scripts" / "validate_fisheye_cxcy.py")]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as e:
        _check(False, "", f"failed to run CUDA smoke test: {e}", errors)
        return

    print("[INFO] validate_fisheye_cxcy.py output:")
    if r.stdout.strip():
        print(r.stdout.strip())
    if r.stderr.strip():
        print(r.stderr.strip())

    _check(
        r.returncode == 0,
        "CUDA rasterizer cx/cy smoke test passed",
        f"CUDA rasterizer cx/cy smoke test failed with code {r.returncode}",
        errors,
    )


def main():
    parser = argparse.ArgumentParser(description="Preflight gate for META + ideal fisheye training.")
    parser.add_argument("--meta_json", type=str, required=True)
    parser.add_argument("--images", type=str, required=True)
    parser.add_argument("--meta_ply", type=str, default="")
    parser.add_argument("--sample_images", type=int, default=200)
    parser.add_argument("--require_zero_distortion", action="store_true")
    parser.add_argument("--cuda_smoke", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    image_root = Path(args.images)
    errors = []

    _check_env(errors)
    _check(meta_json_exists := Path(args.meta_json).exists(), f"meta_json exists: {args.meta_json}", f"meta_json not found: {args.meta_json}", errors)
    _check(image_root.exists(), f"images root exists: {image_root}", f"images root not found: {image_root}", errors)
    _check_meta_ply(args.meta_ply, errors)
    _check_rasterizer(repo_root, errors)

    if meta_json_exists and image_root.exists():
        meta = _load_meta(args.meta_json)
        _check_meta_and_images(
            meta=meta,
            image_root=image_root,
            require_zero_distortion=args.require_zero_distortion,
            sample_images=args.sample_images,
            errors=errors,
        )

    if args.cuda_smoke:
        _cuda_smoke(repo_root, errors)

    if errors:
        print("\nPreflight FAILED")
        for i, e in enumerate(errors, 1):
            print(f"{i}. {e}")
        return 2

    print("\nPreflight PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
