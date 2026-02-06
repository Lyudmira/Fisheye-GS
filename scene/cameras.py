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

import torch
from torch import nn
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrixFromK

class Camera(nn.Module):
    def __init__(
        self,
        colmap_id,
        R,
        T,
        FoVx,
        FoVy,
        image,
        gt_alpha_mask,
        image_name,
        uid,
        fx=None,
        fy=None,
        cx=None,
        cy=None,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        data_device="cuda",
        gt_depth=None,
        depth_map=None,
        normal_map=None,
    ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.depth_map = None
        self.normal_map = None

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
        self.depth = gt_depth.to(self.data_device) if gt_depth is not None else None
        if depth_map is not None:
            if torch.is_tensor(depth_map):
                self.depth_map = depth_map.to(self.data_device)
            else:
                self.depth_map = torch.tensor(depth_map, device=self.data_device).float()
        if normal_map is not None:
            if torch.is_tensor(normal_map):
                self.normal_map = normal_map.to(self.data_device)
            else:
                self.normal_map = torch.tensor(normal_map, device=self.data_device).float()
        self.image_width = self.original_image.shape[2]
        self.image_height = self.original_image.shape[1]

        if gt_alpha_mask is not None:
            self.original_image *= gt_alpha_mask.to(self.data_device)
        else:
            self.original_image *= torch.ones((1, self.image_height, self.image_width), device=self.data_device)

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        if fx is None or fy is None:
            fx = self.image_width / (2 * np.tan(self.FoVx / 2.0))
            fy = self.image_height / (2 * np.tan(self.FoVy / 2.0))
        if cx is None:
            cx = self.image_width / 2.0
        if cy is None:
            cy = self.image_height / 2.0
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.FoVx = 2.0 * np.arctan(self.image_width / (2.0 * self.fx))
        self.FoVy = 2.0 * np.arctan(self.image_height / (2.0 * self.fy))

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrixFromK(
            znear=self.znear,
            zfar=self.zfar,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            width=self.image_width,
            height=self.image_height,
        ).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height    
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]
