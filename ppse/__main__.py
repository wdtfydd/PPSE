"""One NPZ per track, variable track lengths, one track per optimizer step."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from . import PPSE, PPSELoss
from .checkpoint import load
from .metrics import evaluate


def example(channels, t=5):
    rng = np.random.default_rng(42)
    pose = np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (24, 1))
    pixels = rng.normal([320, 240], 25.0, (t, 17, 2))
    return dict(
        frame_ids=np.arange(t),
        dt=np.full(t, 1 / 30),
        tokens=rng.normal(size=(t, 12, channels)),
        bbox=np.tile([320.0, 240.0, 256.0], (t, 1)),
        principal=np.tile([320.0, 240.0], (t, 1)),
        focal=np.full((t, 1), 800.0),
        init_pose=pose,
        init_shape=np.zeros(10),
        init_joints=np.zeros((17, 3)),
        init_root=pose[0],
        cam_angvel=np.zeros((t, 6)),
        keypoints=np.concatenate((pixels, np.ones((t, 17, 1))), -1),
        gt_pose=np.tile(pose, (t, 1, 1)),
        gt_betas=np.zeros((t, 10)),
        gt_joints=rng.normal(0, 0.1, (t, 17, 3)),
        gt_full=pixels,
        gt_local=pixels - [192, 112],
    )


def batch(arrays, device):
    return {
        k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
        for k, v in arrays.items()
        if k != "frame_ids"
    }


def main():
    parser = argparse.ArgumentParser(prog="python -m ppse")
    parser.add_argument("action", choices=["sample", "train", "predict", "evaluate"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--body", action="store_true", help="Use the external SMPL backend"
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint")
    weights.add_argument("--transfer")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf8"))
    if args.action == "sample":
        args.data.mkdir(parents=True, exist_ok=True)
        np.savez(args.data / "synthetic.npz", **example(config["model"]["channels"]))
        return
    files = sorted(args.data.glob("*.npz"))
    if not files:
        parser.error("No NPZ tracks found")
    training = args.action == "train"
    if not training and not args.checkpoint:
        parser.error("Inference requires a full --checkpoint")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.manual_seed(42)
    model = PPSE(**config["model"]).to(args.device).train(training)
    if args.transfer or args.checkpoint:
        load(model, args.transfer or args.checkpoint, bool(args.transfer))
    body = None
    if args.body:
        from lib.models import build_body_model

        body = build_body_model(args.device).eval().requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=True)
    criterion = PPSELoss(**config["loss"])
    if training:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    results = {}
    with torch.set_grad_enabled(training):
        for epoch in range(args.epochs if training else 1):
            for path in files:
                with np.load(path, allow_pickle=False) as arrays:
                    data = batch(arrays, args.device)
                    ids = arrays["frame_ids"]
                if training:
                    optimizer.zero_grad()
                out = model(data, body)
                if training:
                    loss, terms = criterion(out, data)
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite loss on {path.name}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                    print(epoch + 1, path.name, {k: v.item() for k, v in terms.items()})
                elif args.action == "evaluate":
                    for name, values in evaluate(out, data).items():
                        results.setdefault(name, []).append(values.flatten().cpu())
                else:
                    destination = args.output / (path.stem + "_ppse.npz")
                    np.savez(
                        destination,
                        frame_ids=ids,
                        **{k: v[0].cpu().numpy() for k, v in out.items()},
                    )
                    print(destination)
            if training:
                torch.save(
                    {"model": model.state_dict(), "config": config},
                    args.output / "ppse.pt",
                )
    for name, values in results.items():
        print(name, torch.cat(values).mean().item())


if __name__ == "__main__":
    main()
