#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from scene.cameras import Camera
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False

def loadCam(args, id, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.image.size

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    resized_image_rgb = PILtoTorch(cam_info.image, resolution)
    resized_depth_rgb = None
    if cam_info.depth is not None:
        depth_np = cam_info.depth
        if isinstance(depth_np, torch.Tensor):
            depth_t = depth_np.float()
        else:
            depth_t = torch.from_numpy(depth_np).float()
        if depth_t.ndim == 2:
            depth_t = depth_t[None, ...]
        elif depth_t.ndim == 3 and depth_t.shape[-1] == 1:
            depth_t = depth_t.permute(2, 0, 1)
        if depth_t.shape[1:] != (resolution[1], resolution[0]):
            depth_t = F.interpolate(
                depth_t[None, ...],
                size=(resolution[1], resolution[0]),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        resized_depth_rgb = depth_t

    gt_image = resized_image_rgb[:3, ...]
    if resized_depth_rgb is not None:
        depth_mask = resized_depth_rgb[0, ...] > 60000
        gt_depth = resized_depth_rgb[0, ...]
        gt_depth[depth_mask] = 0
    else:
        gt_depth = None

    loaded_mask = None

    if resized_image_rgb.shape[1] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]

    scale_x = float(orig_w) / float(resolution[0])
    scale_y = float(orig_h) / float(resolution[1])

    fx = cam_info.fx if getattr(cam_info, "fx", None) is not None else fov2focal(cam_info.FovX, orig_w)
    fy = cam_info.fy if getattr(cam_info, "fy", None) is not None else fov2focal(cam_info.FovY, orig_h)
    cx = cam_info.cx if getattr(cam_info, "cx", None) is not None else orig_w / 2.0
    cy = cam_info.cy if getattr(cam_info, "cy", None) is not None else orig_h / 2.0

    fx = fx / scale_x
    fy = fy / scale_y
    cx = cx / scale_x
    cy = cy / scale_y

    # Optional depth map (disparity) loading
    depth_map = None
    depth_path = getattr(cam_info, "depth_path", "")
    if depth_path:
        if depth_path.endswith(".npy"):
            depth_np = np.load(depth_path).astype(np.float32)
        else:
            depth_img = Image.open(depth_path).convert("L")
            depth_np = (np.array(depth_img).astype(np.float32)) / 255.0
        if depth_np.ndim == 2:
            depth_np = depth_np[None, ...]
        elif depth_np.ndim == 3 and depth_np.shape[-1] == 1:
            depth_np = depth_np.transpose(2, 0, 1)
        depth_map = torch.from_numpy(depth_np).float()
        if depth_map.shape[1:] != (resolution[1], resolution[0]):
            depth_map = F.interpolate(
                depth_map[None, ...],
                size=(resolution[1], resolution[0]),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

    # Optional normal map loading
    normal_map = getattr(cam_info, "normal_map", None)
    if normal_map is not None:
        if isinstance(normal_map, np.ndarray):
            normal_t = torch.from_numpy(normal_map).permute(2, 0, 1).float()
        else:
            normal_t = torch.tensor(normal_map).permute(2, 0, 1).float()
        if normal_t.shape[1:] != (resolution[1], resolution[0]):
            normal_t = F.interpolate(
                normal_t[None, ...],
                size=(resolution[1], resolution[0]),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        normal_map = normal_t

    cam_data_device = "cpu" if getattr(args, "keep_cam_data_on_cpu", False) else args.data_device
    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  fx=fx, fy=fy, cx=cx, cy=cy,
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=cam_data_device, gt_depth=gt_depth,
                  depth_map=depth_map, normal_map=normal_map)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))

    return camera_list

def camera_to_JSON(id, camera : Camera):
    width = getattr(camera, "image_width", None)
    height = getattr(camera, "image_height", None)
    if width is None:
        width = camera.width
    if height is None:
        height = camera.height
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    fx = camera.fx if hasattr(camera, "fx") else fov2focal(camera.FoVx, width)
    fy = camera.fy if hasattr(camera, "fy") else fov2focal(camera.FoVy, height)
    cx = camera.cx if hasattr(camera, "cx") else width / 2.0
    cy = camera.cy if hasattr(camera, "cy") else height / 2.0
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : width,
        'height' : height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fy,
        'fx' : fx,
        'cx' : cx,
        'cy' : cy
    }
    return camera_entry
