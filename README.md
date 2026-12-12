# CAMS-FGEAR 双目立体匹配

CAMR-Stereo 基于 CGI-Stereo，从校正后的左右图像预测以像素为单位的稠密视差。项目包含 CGI-Stereo 基线、Scene Flow 预训练、KITTI 微调，以及在 KITTI、Middlebury、ETH3D 和自定义 Fire Stereo 数据上的本地评估脚本。

![CAMR-Stereo 模型架构](./figs/arch.png)

- **CAMS** 使用坐标注意力和多尺度卷积，将图像上下文与匹配代价体中的几何特征融合。[模块结构图](./figs/CAMS.png)
- **FGEAR** 利用初始视差将右图重投影到左视角，并结合重建误差与多尺度特征预测视差残差。[模块结构图](./figs/FGEAR.png)

## 环境配置

建议在 Linux 和支持 CUDA 的 NVIDIA GPU 上运行训练和评估。以下命令在仓库根目录执行。先按显卡驱动和 CUDA 环境安装配套的 PyTorch 与 torchvision。[PyTorch 安装指南](https://docs.pytorch.org/get-started/locally/)

```bash
python -m pip install numpy pillow opencv-python scikit-image matplotlib tqdm tensorboardX timm
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

训练和评估使用 CUDA。模型初始化时，`timm` 会加载 MobileNetV2 主干的预训练权重。首次运行需要能下载该权重，或提前准备本地缓存。

### 模型注册

当前源码将模型类定义为 `CAMS_FGEAR`，但 [models/__init__.py](./models/__init__.py) 尝试导入 `CAMS_FGEAR`，直接运行会遇到导入错误。运行下方命令前，将该文件的模型导入改为以下写法，并保留注册表中的 `"CAMS_FGEAR": CAMS_FGEAR`。

```python
from .CAMS_FGEAR import CAMS_FGEAR
```

训练与评估命令使用 `--model CAMS_FGEAR` 选择 CAMS-FGEAR。运行基线时，使用 `--model CGI_Stereo` 并选择相应的权重。

## 数据准备

命令中的 `/path/to/...` 需替换为本机路径。权重文件及数据集需单独准备。训练使用 [filenames/](./filenames/) 中的列表，每行依次填写左图、右图和左视差真值，三列均为相对路径，以空格分隔。

### 公开数据集来源

| 数据集 | 发布方 | 项目用法与下载内容 | 官方网址 |
| --- | --- | --- | --- |
| Scene Flow | 弗赖堡大学计算机视觉组 | 用于预训练和测试。下载 FlyingThings3D、Driving 和 Monkaa 的 final-pass PNG 图像及 Disparity 视差数据。 | [Scene Flow 数据集下载页](https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html) |
| KITTI 2012 | KITTI Vision Benchmark Suite（卡尔斯鲁厄理工学院与芝加哥丰田技术研究院） | 用于微调和本地评估。登录官网下载 Stereo/Optical Flow 数据包。 | [KITTI Stereo 2012 下载页](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo) |
| KITTI 2015 | KITTI Vision Benchmark Suite（卡尔斯鲁厄理工学院与芝加哥丰田技术研究院） | 用于微调和本地评估。登录官网下载 Stereo 2015 / Flow 2015 / Scene Flow 2015 数据包。 | [KITTI Stereo 2015 下载页](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo) |
| Middlebury v3 | Middlebury Stereo Evaluation（Daniel Scharstein、Heiko Hirschmüller） | 用于跨数据集评估。默认使用半分辨率，下载 `MiddEval3-data-H.zip` 和左视差真值 `MiddEval3-GT0-H.zip`。 | [Middlebury v3 下载页](https://vision.middlebury.edu/stereo/submit3/) |
| ETH3D | ETH3D Benchmark 项目 | 用于跨数据集评估。在 **Low-res two-view → Training data** 下载图像和视差真值。 | [ETH3D 数据集下载页](https://www.eth3d.net/datasets) |

### 数据目录

| 数据集 | 脚本期望的目录 |
| --- | --- |
| Scene Flow | 根目录下包含 `frames_finalpass/` 与 `disparity/`。按附带清单组织 `TRAIN/` 和 `TEST/`，使用 final-pass PNG 图像及 PFM 视差。 |
| KITTI 2012 | `training/` 下包含 `colored_0/`、`colored_1/` 和 `disp_occ/`。 |
| KITTI 2015 | `training/` 下包含 `image_2/`、`image_3/` 和 `disp_occ_0/`。 |
| Middlebury v3 | 以半分辨率为例，根目录下包含 `trainingH/` 和 `testH/`。`trainingH/<场景>/` 内包含 `im0.png`、`im1.png`、`disp0GT.pfm` 和 `mask0nocc.png`。脚本会读取两个目录，只对带真值的训练场景计算指标。 |
| ETH3D | 使用低分辨率双视图数据。`two_view_training/<场景>/` 内包含 `im0.png` 和 `im1.png`，`two_view_training_gt/<场景>/` 内包含 `disp0GT.pfm` 和 `mask0nocc.png`。 |
| Fire Stereo | 准备左图、右图和二维 `.npy` 视差真值三个目录。脚本分别对文件排序，再按索引配对，三个目录的文件数和排序后的样本顺序应一致。 |

## 训练

### 1. Scene Flow 预训练

```bash
python train_sceneflow.py --model CAMS_FGEAR \
  --datapath /path/to/SceneFlow \
  --trainlist ./filenames/sceneflow_train.txt \
  --testlist ./filenames/sceneflow_test.txt \
  --epochs 20 --batch_size 4 --test_batch_size 4 \
  --logdir ./exp/sceneflow/first
```

如需按项目中的两阶段流程训练，在进入 KITTI 微调前，用第一阶段的权重初始化第二阶段。

```bash
python train_sceneflow.py --model CAMS_FGEAR \
  --datapath /path/to/SceneFlow \
  --epochs 20 --batch_size 4 --test_batch_size 4 \
  --loadckpt ./exp/sceneflow/first/checkpoint_000019.ckpt \
  --logdir ./exp/sceneflow/second
```

### 2. KITTI 微调

`--datapath_12` 和 `--datapath_15` 分别指向两个数据集中包含 `training/` 的目录。只运行了一轮 Scene Flow 预训练时，将下面的权重路径改为 `./exp/sceneflow/first/checkpoint_000019.ckpt`。

```bash
python train_kitti.py --model CAMS_FGEAR \
  --datapath_12 /path/to/KITTI2012 \
  --datapath_15 /path/to/KITTI2015 \
  --trainlist ./filenames/kitti12_15_all.txt \
  --testlist ./filenames/kitti15_val.txt \
  --loadckpt ./exp/sceneflow/second/checkpoint_000019.ckpt \
  --batch_size 4 --test_batch_size 4 \
  --logdir ./exp/kitti
```

默认 KITTI 训练清单包含验证清单中的全部 20 个样本。需要独立验证时，从训练清单中剔除这些样本，并通过 `--trainlist` 传入新清单。

训练将 TensorBoard 日志与 `checkpoint_XXXXXX.ckpt` 保存到 `--logdir`。批大小可按显存调整。`--loadckpt` 用已有模型权重初始化训练，`--resume` 从同一日志目录的最新检查点恢复模型、优化器和训练进度。

## 评估与可视化

将 `--loadckpt` 指向与 `--model` 对应的检查点。以下示例用 KITTI 微调后的权重评估 KITTI，并用 Scene Flow 权重在其他数据集上评估跨数据集泛化。

```bash
# KITTI 2015。评估 KITTI 2012 时，使用 --kitti 2012 并替换数据路径。
python test_kitti.py --model CAMS_FGEAR --kitti 2015 \
  --datapath /path/to/KITTI2015/training \
  --loadckpt /path/to/kitti.ckpt --savepath ./demo/kitti2015

# Middlebury v3 半分辨率
python test_mid.py --model CAMS_FGEAR --resolution H \
  --datapath /path/to/Middlebury --loadckpt /path/to/sceneflow.ckpt

# ETH3D 低分辨率双视图
python test_eth3d.py --model CAMS_FGEAR \
  --datapath /path/to/ETH3D --loadckpt /path/to/sceneflow.ckpt

# Fire Stereo
python test_fire.py --model CAMS_FGEAR \
  --limg_path /path/to/fire/left --rimg_path /path/to/fire/right \
  --disp_gt_path /path/to/fire/disparity \
  --loadckpt /path/to/sceneflow.ckpt --savepath ./demo/fire
```

这些脚本需要视差真值，输出本地评估指标和伪彩色视差图。KITTI 与 Fire Stereo 使用 `--savepath` 指定输出目录，Middlebury 与 ETH3D 分别写入 `./demo/middlebury/` 和 `./demo/ETH3D/`。Scene Flow 的 EPE、D1 和坏点率由训练脚本在每轮结束时计算。

仓库中的定性结果可查看 [Scene Flow 对比](./figs/scene_flow_comp.png)、[KITTI 对比](./figs/kitti_comp.png) 和 [跨数据集泛化对比](./figs/gen_comp.png)。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [models/](./models/) | CGI-Stereo 基线、CAMS-FGEAR 及训练损失 |
| [datasets/](./datasets/) | 数据加载、视差读取和数据增强 |
| [filenames/](./filenames/) | Scene Flow 和 KITTI 样本清单 |
| [utils/](./utils/) | 评估指标、日志和可视化工具 |
| [figs/](./figs/) | 模型架构、模块示意图及实验对比图 |

## 引用与许可

本项目基于 Gangwei Xu、Huan Zhou 和 Xin Yang 的 CGI-Stereo。使用其中的基线或沿用其实现时，请引用原论文。[上游仓库](https://github.com/gangweix/CGI-Stereo) · [原论文](https://arxiv.org/abs/2301.02789)

```bibtex
@article{xu2023cgi,
  title   = {CGI-Stereo: Accurate and Real-Time Stereo Matching via Context and Geometry Interaction},
  author  = {Xu, Gangwei and Zhou, Huan and Yang, Xin},
  journal = {arXiv preprint arXiv:2301.02789},
  year    = {2023}
}
```

CGI-Stereo 上游代码采用 MIT 许可。分发上游代码及其修改时，请保留上游版权和许可声明。当前项目尚未附带 `LICENSE` 文件。各数据集适用各自的使用条款。[CGI-Stereo 上游许可证](https://github.com/gangweix/CGI-Stereo/blob/main/LICENSE)
