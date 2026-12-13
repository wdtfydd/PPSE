import torch
from torch import nn


def project(joints, camera, data, resolution=256.0, virtual_focal=5000.0):
    """Local and full-frame perspective projections, in pixels."""
    scale, shift = camera[..., :1], camera[..., 1:]
    side, offset = data["bbox"][..., 2:], data["bbox"][..., :2] - data["principal"]
    local_z = 2 * virtual_focal / (resolution * scale)
    full_z = 2 * data["focal"] / (side * scale)
    full_shift = shift + 2 * offset / (side * scale)

    def pixels(xy, depth, focal, center):
        relative = joints + torch.cat((xy, depth), -1).unsqueeze(-2)
        return relative[..., :2] / relative[..., 2:].clamp_min(1e-4) * focal + center

    return (
        pixels(shift, local_z, virtual_focal, resolution / 2),
        pixels(
            full_shift,
            full_z,
            data["focal"].unsqueeze(-2),
            data["principal"].unsqueeze(-2),
        ),
    )


def distance(pred, target):
    if pred.shape != target.shape:
        raise ValueError("Target shape does not match prediction")
    valid = torch.isfinite(target).all(-1)
    return (pred[valid] - target[valid]).norm(dim=-1).sum() / valid.sum().clamp_min(1)


class PPSELoss(nn.Module):
    def __init__(
        self, smpl=1.0, joints=1.0, local=0.001, full=0.001, world=0.0, contact=0.0
    ):
        super().__init__()
        self.weights = dict(
            smpl=smpl,
            joints=joints,
            local=local,
            full=full,
            world=world,
            contact=contact,
        )

    def forward(self, out, data):
        terms = {}
        if self.weights["smpl"]:
            terms["smpl"] = sum(
                (out[k] - data["gt_" + k]).abs().mean() for k in ("pose", "betas")
            )
        if self.weights["joints"]:
            terms["joints"] = distance(out["joints"], data["gt_joints"])
        if self.weights["local"] or self.weights["full"]:
            local, full = project(
                out.get("smpl_joints", out["joints"]), out["camera"], data
            )
            if self.weights["local"]:
                terms["local"] = distance(local, data["gt_local"])
            if self.weights["full"]:
                terms["full"] = distance(full, data["gt_full"])
        if self.weights["world"]:
            terms["world"] = distance(out["trans_world"], data["gt_world"])
        if self.weights["contact"]:
            terms["contact"] = torch.nn.functional.binary_cross_entropy(
                out["contact"], data["gt_contact"]
            )
        if not terms:
            raise ValueError("Enable at least one loss")
        return sum(self.weights[k] * v for k, v in terms.items()), terms
