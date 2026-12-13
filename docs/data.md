# PPSE inputs and implementation notes

## From video to cached tracks

The core package works independently on NPZ files. The optional video adapter uses the original detection, ViTPose, HMR 2.0 and SMPL tools. Install their [Linux environment](https://github.com/yohanshin/WHAM/blob/2b54f7797391c94876848b905ed875b154c4a295/docs/INSTALL.md) and [demo assets](https://github.com/yohanshin/WHAM/tree/2b54f7797391c94876848b905ed875b154c4a295#installation) separately, including the licensed body models. DPVO is unnecessary in local mode. Run from the external checkout so that its relative dataset and checkpoint paths resolve.

```bash
# Start in the PPSE repository, with the external environment active
PPSE_ROOT=$PWD
python -m pip install -e .
cd /path/to/WHAM
git rev-parse HEAD  # reference revision 2b54f7797391c94876848b905ed875b154c4a295
python -m ppse.video /path/to/video.mp4 "$PPSE_ROOT/runs/tracks" --device cuda
# After training a compatible PPSE model
python -m ppse predict --config "$PPSE_ROOT/configs/ppse.yaml" \
  --data "$PPSE_ROOT/runs/tracks" --checkpoint "$PPSE_ROOT/runs/ppse.pt" \
  --body --device cuda --output "$PPSE_ROOT/runs/predictions"
```

The detector drops tracks shorter than 30 frames. Video mode assumes a constant frame rate, an image-centered principal point and focal length equal to the image diagonal. Replace these estimates with calibration when available. The adapter uses offline box smoothing. For forecasting, process only the observed prefix. Split videos before extracting overlapping clips. Each file is an independent track with new filter state.

## NPZ schema

Use numeric arrays without pickle. Each clip has T frames, no batch axis on disk. Inputs use COCO joint order. Network batches add a leading B axis. The CLI takes one clip per update. `python -m ppse sample --config configs/ppse.yaml --data runs/example` writes a shape example.

| Key | Shape | Meaning |
|---|---|---|
| frame_ids | T | Original frame numbers |
| dt | T | Seconds since previous frame, nominal interval at frame zero |
| keypoints | T × 17 × 3 | Full-image x, y in pixels and confidence |
| bbox | T × 3 | Crop center x, y and square side in pixels |
| focal, principal | T × 1, T × 2 | Focal length and optical center in pixels |
| tokens | T × 12 × 1280 | ViT spatial map averaged to 4 × 3 bins in raster order |
| init_pose | 24 × 6 | First two rows of each SMPL rotation matrix, row-major |
| init_shape | 10 | Initial SMPL beta coefficients |
| init_joints | 17 × 3 | Initial 3D joints, centered on hip midpoint, meters |

For training add independent targets. Disable each unavailable term by setting its YAML loss weight to zero. Detections alone do not supply ground truth.

| Key | Shape | Meaning |
|---|---|---|
| gt_pose, gt_betas | T × 24 × 6, T × 10 | SMPL targets in the same representation |
| gt_joints | T × 17 × 3 | Hip-centered joints in meters |
| gt_local, gt_full | T × 17 × 2 each | Projected pixel coordinates on the 256-square crop and on the full frame |
| gt_vertices | T × 6890 × 3 | Optional hip-centered mesh in meters for PVE |

Missing coordinate targets may use NaN during training. SMPL labels must be complete when used. Evaluation expects complete 3D joints. It reports frame-weighted errors for the supplied 17 joints, including similarity alignment for PA-MPJPE. ACCEL uses second differences on equally spaced frames. Use the benchmark's joint mapping and split before comparing to published results. With `--body`, evaluation and projection use SMPL joints. Otherwise they use the intermediate joint predictions. The 3D auxiliary loss always supervises the intermediate head.

Prediction saves one `*_ppse.npz` per input with frame IDs, filtered keypoints, joints, 6D pose, betas, camera (scale and two shifts), contact scores and optional attention, mesh and world outputs. Keep output directories separate from input tracks.

## Reconstruction choices

![Manuscript VMFCA diagram](fig5.png)

- Kalman filtering uses independent position/velocity blocks. The process variance, observation variance, confidence cutoff and reset gap are configurable estimates. Time steps use the original frame IDs.
- The 88 initialization values are 51 joint coordinates plus 37 observation features. They initialize three 512-wide LSTM layers. Decoder initialization includes all 24 pose rotations and 10 shape coefficients.
- A single key would always get unit attention. VMFCA projects 12 ViT regions to width 1024 and uses eight heads per frame. A mean visual residual keeps the query length at one. The concatenated 2048 features are projected to the recurrent decoder width.
- The camera head uses positive scale. With box side b, crop resolution r and scale s, the two depths use 2f/(bs) and 2f_virtual/(rs). This uses a focal/scale ratio for the depth conversion in place of the additive expression in Eq. 28. Full-frame offsets use box centers relative to the optical center. Virtual focal length defaults to 5000 pixels.
- The four default weights are engineering defaults. Ablations can set kalman to false, fusion to none (motion only) or concat (pooled visual features), or loss.full to zero. The historical Transformer comparison is only reported in the paper table.
- For optional world recovery set model.global_motion to true and supply init_root (6,) and cam_angvel (T,6) in the upstream convention. Video extraction does not infer these arrays. Supply them from calibrated motion or SLAM. The world origin is the position before the first integrated step. With the body backend, the refiner uses four foot points and contact scores. This port omits the upstream hard velocity reset. To train the extra heads supply gt_world (T,3) and gt_contact (T,4) and add positive world and contact weights under loss. Without this supervision or suitable transferred weights those outputs are untrained. No future trajectory is predicted.
- Only load checkpoints from trusted sources, especially with older PyTorch. Matching tensor dimensions permit partial transfer but do not establish the accuracy of transferred weights.
