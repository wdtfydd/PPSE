import torch


def joint_errors(pred, target):
    """Per-frame MPJPE and similarity-aligned MPJPE in millimeters."""
    if not torch.isfinite(target).all() or target.shape != pred.shape:
        raise ValueError("Evaluation requires complete matched 3D joints")
    x = pred - pred.mean(-2, keepdim=True)
    y = target - target.mean(-2, keepdim=True)
    u, s, vh = torch.linalg.svd(x.transpose(-1, -2) @ y)
    signs = torch.ones_like(s)
    signs[..., -1] = torch.linalg.det(u @ vh).sign()
    rot = (u * signs.unsqueeze(-2)) @ vh
    scale = (s * signs).sum(-1) / x.square().sum((-1, -2)).clamp_min(1e-12)
    aligned = scale[..., None, None] * (x @ rot)
    return {
        "MPJPE_mm": (pred - target).norm(dim=-1).mean(-1) * 1000,
        "PA_MPJPE_mm": (aligned - y).norm(dim=-1).mean(-1) * 1000,
    }


def evaluate(out, data):
    joints = out.get("smpl_joints", out["joints"])
    target = data["gt_joints"]
    errors = joint_errors(joints, target)
    if joints.size(1) >= 3 and torch.allclose(data["dt"][:, 1:], data["dt"][:, 1:2]):
        delta = joints - target
        accel = delta[:, 2:] - 2 * delta[:, 1:-1] + delta[:, :-2]
        errors["ACCEL_mm_per_frame2"] = accel.norm(dim=-1).mean(-1) * 1000
    if "vertices" in out and "gt_vertices" in data:
        errors["PVE_mm"] = (out["vertices"] - data["gt_vertices"]).norm(dim=-1).mean(
            -1
        ) * 1000
    return errors
