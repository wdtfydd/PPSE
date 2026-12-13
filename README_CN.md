# Fast and Temporally Stable 3D Human Pose and Shape Estimation from Monocular Videos

Kai Chen · Guoyu Fang · Xiaodong Zhao · Yanxin Wang · Anlei Zhang · Shujie Kong · Lu Liu

**PPSE** · Pedestrian Pose and Shape Estimation · [English](README.md)

![论文网络结构图](docs/fig1.png)

## 方法概览

PPSE 从单目视频中逐帧估计行人的三维姿态和体型。模型先对每位行人的 17 个二维关键点独立进行卡尔曼滤波，再结合首帧三维骨架和边界框信息，通过 LSTM 预测三维关节。VMFCA 用运动特征查询当前帧的 12 个视觉区域，最后由递归解码器回归 SMPL 参数。

本仓库依据论文重新实现方法。原训练权重已遗失。多区域注意力是此次重建采用的实现选择，详细差异见[接口与实现说明](docs/data.md)。全局轨迹恢复默认关闭，用于恢复已观察到的运动。

## Linux 快速开始

使用 Python 3.9 或更高版本。以下命令用合成数据执行一次参数更新，保存并加载权重，导出推理结果并计算误差，无需外部模型文件。

```bash
git clone https://github.com/wdtfydd/PPSE.git
cd PPSE
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
python -m unittest discover -s tests -v
bash tests/smoke.sh
```

## 训练、推理与评价

按[数据说明](docs/data.md)准备每人每段视频一个 NPZ 文件。训练和评价需要相应标注。以下命令使用已缓存的特征。在配置好外部人体模型的环境里加入 `--body` 可以输出网格和 SMPL 回归关节。

```bash
python -m ppse train --config configs/ppse.yaml --data data/train --epochs 10 --device cuda
python -m ppse predict --config configs/ppse.yaml --data data/test --checkpoint runs/ppse.pt --device cuda
python -m ppse evaluate --config configs/ppse.yaml --data data/test --checkpoint runs/ppse.pt --device cuda
```

训练时可用 `--transfer PATH` 从可信的外部检查点迁移同名且形状匹配的参数。程序会列出已加载、跳过和新初始化的参数。预测和评价要求完整 PPSE 检查点。合成数据生成的权重仅供测试。

## 论文报告结果

数值来自论文表 1、表 2。本次代码重建未重新测量。耗时仅统计 RTX 3060 上的重建网络，预处理和可视化不计入其中。

| Dataset | MPJPE ↓ | PA-MPJPE ↓ | PVE ↓ | ACCEL ↓ |
|---|---:|---:|---:|---:|
| 3DPW | 57.7 | 36.0 | 68.2 | — |
| MPI-INF-3DHP | 86.8 | 56.9 | — | 6.7 |

### 3DPW · Ablation

| Variant | MPJPE ↓ | PA-MPJPE ↓ | PVE ↓ | s/frame ↓ |
|---|---:|---:|---:|---:|
| Transformer | 57.9 | 36.2 | 69.1 | 0.094 |
| w/o Kalman filter | 59.5 | 37.2 | 69.6 | 0.014 |
| w/o image features | 61.7 | 39.0 | 72.1 | 0.013 |
| w/o VMFCA | 61.6 | 38.3 | 71.6 | 0.011 |
| w/o full-image loss | 58.0 | 36.9 | 69.6 | 0.016 |
| **Full model** | **57.7** | **36.0** | **68.2** | **0.016** |

![论文中的人体重建结果](docs/fig6.png)

## 引用与致谢

[论文引用信息](README.md#citation) · [上游许可](ppse/LICENSE.upstream)

递归网络基于 [WHAM 官方实现](https://github.com/yohanshin/WHAM/tree/2b54f7797391c94876848b905ed875b154c4a295) 修改。视频处理依赖 ViTPose、HMR 2.0 和 SMPL。外部权重、数据集和人体模型文件须按各自许可单独获取。
