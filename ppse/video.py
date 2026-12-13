"""Optional Linux video adapter. Run from the configured upstream checkout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def extract(video, output, device):
    import cv2
    from lib.models import build_body_model
    from lib.models.preproc.detector import DetectionModel
    from lib.models.preproc.extractor import FeatureExtractor
    from lib.models.preproc.backbone.utils import process_image

    cap = cv2.VideoCapture(video)
    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not cap.isOpened() or fps <= 0:
        raise ValueError("Cannot read video or its frame rate")
    detector = DetectionModel(device)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detector.track(frame, fps, count)
    cap.release()
    if not detector.tracking_results["keypoints"]:
        raise ValueError("No pedestrian detections")
    tracks = detector.process(fps)
    del detector
    if not tracks:
        raise ValueError("No sufficiently long tracks")
    if not Path("checkpoints/hmr2a.ckpt").is_file():
        raise FileNotFoundError(
            "Expected checkpoints/hmr2a.ckpt in the upstream checkout"
        )
    model = FeatureExtractor(device).model.eval()
    body = build_body_model(device)
    events = {}
    for identity, track in tracks.items():
        track["tokens"] = []
        for i, fid in enumerate(track["frame_id"]):
            events.setdefault(int(fid), []).append((identity, i))
    cap = cv2.VideoCapture(video)
    for fid in range(max(events) + 1):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Video ended before last detection")
        for identity, i in events.get(fid, []):
            track = tracks[identity]
            cx, cy, scale = track["bbox"][i]
            patch, _ = process_image(frame[..., ::-1], [cx, cy], scale, 256, 256)
            image = torch.from_numpy(patch).float().unsqueeze(0).to(device)
            features = model.backbone(image[:, :, :, 32:-32])
            spatial = F.adaptive_avg_pool2d(features, (4, 3)).flatten(2).transpose(1, 2)
            track["tokens"].append(spatial[0].cpu().numpy())
            if i == 0:
                root, pose, beta, _ = model(image, encode=False)
                mesh = body.get_output(
                    global_orient=root, body_pose=pose, betas=beta, pose2rot=False
                )
                track["init_pose"] = (
                    torch.cat((root, pose), 1)[0, :, :2].reshape(24, 6).cpu().numpy()
                )
                track["init_shape"] = beta[0].cpu().numpy()
                track["init_joints"] = mesh.joints[0, :17].cpu().numpy()
    cap.release()
    output.mkdir(parents=True, exist_ok=True)
    for identity, track in tracks.items():
        ids = np.asarray(track["frame_id"]).reshape(-1)
        box = track["bbox"].copy()
        box[:, 2] *= 200.0
        np.savez(
            output / f"track_{identity}.npz",
            frame_ids=ids,
            bbox=box,
            keypoints=track["keypoints"],
            tokens=np.stack(track["tokens"]),
            dt=np.diff(ids, prepend=ids[0] - 1) / fps,
            focal=np.full((len(ids), 1), np.hypot(w, h)),
            principal=np.tile([w / 2, h / 2], (len(ids), 1)),
            **{k: track[k] for k in ("init_pose", "init_shape", "init_joints")},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    extract(args.video, args.output, args.device)
