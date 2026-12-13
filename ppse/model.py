"""PPSE reconstruction network. Each batch row holds one track."""

import torch
from torch import nn
from torch.nn import functional as F

from .kalman_filter import smooth
from .recurrent import (
    MultiSourceMotionEncoder,
    MultiSourceMotionDecoder,
    TrajectoryDecoder,
    TrajectoryRefiner,
)
from .vmfca import VMFCA


def rotations(x):
    a, b = x.chunk(2, -1)
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), -2)


def rollout(root, displacement):
    orientation = rotations(root)
    step = (orientation[:, :-1] @ displacement.unsqueeze(-1)).squeeze(-1)
    return orientation[:, 1:], step.cumsum(1)


class PPSE(nn.Module):
    def __init__(
        self,
        hidden=512,
        layers=3,
        channels=1280,
        width=1024,
        heads=8,
        fusion="vmfca",
        kalman=True,
        filter_options=None,
        global_motion=False,
    ):
        super().__init__()
        self.kalman = kalman
        self.options = filter_options or {}
        self.fusion = fusion
        self.global_motion = global_motion
        dim = hidden + 51
        self.motion_encoder = MultiSourceMotionEncoder(
            37, hidden, 0.15, "LSTM", layers, 17
        )
        if fusion == "vmfca":
            self.fuse = VMFCA(dim, channels, width, heads)
        elif fusion == "concat":
            self.fuse = nn.Sequential(
                nn.Linear(dim + channels, width), nn.ReLU(), nn.Linear(width, dim)
            )
        elif fusion != "none":
            raise ValueError("fusion must be vmfca, concat or none")
        self.motion_decoder = MultiSourceMotionDecoder(dim, "LSTM", layers)
        if global_motion:
            self.trajectory_decoder = TrajectoryDecoder(dim, "LSTM", layers)
            self.trajectory_refiner = TrajectoryRefiner(dim, hidden, "LSTM", 2)

    def forward(self, data, body=None):
        points, box, dt = data["keypoints"], data["bbox"], data["dt"]
        b, t = points.shape[:2]
        if (box[..., 2] <= 0).any() or (dt <= 0).any() or (data["focal"] <= 0).any():
            raise ValueError(
                "Expected positive box sides, time intervals and focal lengths"
            )
        xy = (
            smooth(points, dt, **self.options)
            if self.kalman
            else points[..., :2].nan_to_num()
        )
        local = (xy - box[..., None, :2]) / box[..., None, 2:]
        center = box[..., :2] - data["principal"]
        position = torch.cat((center, box[..., 2:]), -1) / data["focal"]
        x = torch.cat((local.flatten(2), position), -1)
        init = torch.cat((data["init_joints"].reshape(b, 1, 51), x[:, :1]), -1)
        joints, context = self.motion_encoder(x, init)
        out = dict(joints=joints, filtered=xy)
        fused = context
        if self.fusion == "vmfca":
            fused, out["attention"] = self.fuse(context, data["tokens"])
        elif self.fusion == "concat":
            fused = context + self.fuse(
                torch.cat((context, data["tokens"].mean(2)), -1)
            )

        pose, shape, camera, contact = self.motion_decoder(
            fused, data["init_pose"], data["init_shape"]
        )
        # Positive weak-perspective scale. Translation is in meters.
        camera = torch.cat((F.softplus(camera[..., :1]) + 1e-4, camera[..., 1:]), -1)
        out.update(
            pose=pose.reshape(b, t, 24, 6),
            betas=shape,
            camera=camera,
            contact=contact.sigmoid(),
        )
        if body is not None:
            matrices = rotations(out["pose"]).reshape(-1, 24, 3, 3)
            mesh = body.get_output(
                body_pose=matrices[:, 1:],
                global_orient=matrices[:, :1],
                betas=shape.reshape(-1, 10),
                pose2rot=False,
            )
            out["vertices"] = mesh.vertices.reshape(b, t, -1, 3)
            out["smpl_joints"] = mesh.joints.reshape(b, t, -1, 3)[:, :, :17]
        if self.global_motion:
            root, step = self.trajectory_decoder(
                context, data["init_root"].reshape(b, 1, 6), data["cam_angvel"]
            )
            if body is not None:
                rot, trans = rollout(root, step)
                world_from_cam = rot @ matrices[:, 0].reshape(b, t, 3, 3).transpose(
                    -1, -2
                )
                feet = mesh.feet.reshape(b, t, 4, 3) @ world_from_cam.transpose(-1, -2)
                state = dict(
                    poses_root_r6d=root,
                    feet=feet + trans.unsqueeze(2),
                    contact=out["contact"],
                )
                root, step = self.trajectory_refiner(context, step, state, dt)
            out["root_world"], out["trans_world"] = rollout(root, step)
        return out
