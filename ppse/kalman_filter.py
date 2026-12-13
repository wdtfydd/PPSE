"""Independent constant-velocity filters for each track, joint and axis."""

import torch


@torch.no_grad()
def smooth(points, dt, threshold=0.3, q=3000.0, r=9.0, max_gap=0.5):
    # The x and y blocks of the paper's 4x4 covariance are independent.
    if q < 0 or r <= 0 or max_gap <= 0 or (dt <= 0).any():
        raise ValueError("Invalid noise, gap or frame interval")
    x = torch.zeros_like(points[:, 0, :, :2])
    v = torch.zeros_like(x)
    a = torch.full_like(x, r)
    b = torch.zeros_like(x)
    c = torch.full_like(x, q)
    age = torch.full_like(x, float("inf"))
    result = []
    for frame, delta in zip(points.unbind(1), dt.unbind(1)):
        d = delta[:, None, None]
        z = frame[..., :2]
        valid = (frame[..., 2:] >= threshold) & torch.isfinite(z).all(-1, keepdim=True)
        age = age + d
        reset = age > max_gap
        x = x + v * d
        a = a + 2 * d * b + d * d * c + q * d**4 / 4
        b = b + d * c + q * d**3 / 2
        c = c + q * d * d
        residual = torch.where(valid, z - x, torch.zeros_like(x))
        k = torch.where(valid, a / (a + r), torch.zeros_like(a))
        h = torch.where(valid, b / (a + r), torch.zeros_like(b))
        x = torch.where(
            reset, torch.where(valid, z, torch.zeros_like(x)), x + k * residual
        )
        v = torch.where(reset, torch.zeros_like(v), v + h * residual)
        a, b, c = (
            torch.where(reset, torch.full_like(a, r), (1 - k) * a),
            torch.where(reset, torch.zeros_like(b), (1 - k) * b),
            torch.where(reset, torch.full_like(c, q), c - h * b),
        )
        age = torch.where(valid, torch.zeros_like(age), age)
        result.append(x)
    return torch.stack(result, 1)
