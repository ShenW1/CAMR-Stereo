# CAMR-Stereo

CAMR-Stereo builds on CGI-Stereo to estimate dense disparity, in pixels, from rectified stereo image pairs. The repository includes the CGI-Stereo baseline, Scene Flow pretraining, KITTI fine-tuning, and local evaluation on KITTI, Middlebury, ETH3D, and custom Fire Stereo data.

![CAMR-Stereo architecture](./figs/arch.png)

- **CAMS** combines image context with geometric features in the matching cost volume using coordinate attention and multi-scale convolutions. [CAMS architecture](./figs/CAMS.png)
- **FGEAR** uses the initial disparity to warp the right image to the left viewpoint, then predicts a disparity residual from the reconstruction error and multi-scale features. [FGEAR architecture](./figs/FGEAR.png)

## Setup

Training and evaluation require an NVIDIA GPU with CUDA. Linux is recommended. Run the following commands from the repository root. First, install compatible versions of PyTorch and torchvision for your platform and CUDA environment. [PyTorch installation guide](https://docs.pytorch.org/get-started/locally/)

```bash
python -m pip install numpy pillow opencv-python scikit-image matplotlib tqdm tensorboardX timm
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Model initialization uses `timm` to load pretrained MobileNetV2 weights. The first run needs access to the weight download unless the weights are already cached locally.

Use `--model CAMS_FGEAR` for CAMR-Stereo or `--model CGI_Stereo` for the baseline. When loading a checkpoint, use one trained with the selected model. [Model registry](./models/__init__.py)

## Data Preparation

Replace `/path/to/...` in the examples with your local paths. Obtain the datasets and any checkpoints separately. The training scripts read sample lists from [filenames/](./filenames/). Each line lists the left image, right image, and left-view disparity ground truth in that order. Use space-separated paths relative to the dataset root.

### Public Dataset Sources

| Dataset | Provider | Required files | Official download page |
| --- | --- | --- | --- |
| Scene Flow | Computer Vision Group, University of Freiburg | Download the final-pass PNG images and disparity data for FlyingThings3D, Driving, and Monkaa. | [Scene Flow datasets](https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html) |
| KITTI 2012 | KITTI Vision Benchmark Suite, Karlsruhe Institute of Technology and Toyota Technological Institute at Chicago | Sign in and download the stereo/optical flow dataset. | [KITTI Stereo 2012](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo) |
| KITTI 2015 | KITTI Vision Benchmark Suite, Karlsruhe Institute of Technology and Toyota Technological Institute at Chicago | Sign in and download the stereo 2015 / flow 2015 / scene flow 2015 dataset. | [KITTI Stereo 2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo) |
| Middlebury v3 | Middlebury Stereo Evaluation, Daniel Scharstein and Heiko Hirschmüller | For the default half-resolution evaluation, download `MiddEval3-data-H.zip` and `MiddEval3-GT0-H.zip`. | [Middlebury Stereo Evaluation v3](https://vision.middlebury.edu/stereo/submit3/) |
| ETH3D | ETH3D Benchmark | Under **Low-res two-view → Training data**, download the images and ground truth. | [ETH3D datasets](https://www.eth3d.net/datasets) |

### Fire Stereo Dataset

Fire Stereo is a custom stereo dataset of flames used for evaluation in this repository. [Download Fire Stereo from Quark Drive](https://pan.quark.cn/s/07fc75eb24b8)

### Directory Layout

| Dataset | Expected layout |
| --- | --- |
| Scene Flow | Place `frames_finalpass/` and `disparity/` under the dataset root. Match the `TRAIN/` and `TEST/` paths in the supplied lists. Use final-pass PNG images and PFM disparity maps. |
| KITTI 2012 | `training/` contains `colored_0/`, `colored_1/`, and `disp_occ/`. |
| KITTI 2015 | `training/` contains `image_2/`, `image_3/`, and `disp_occ_0/`. |
| Middlebury v3 | For half resolution, the root contains `trainingH/` and `testH/`. Each `trainingH/<scene>/` contains `im0.png`, `im1.png`, `disp0GT.pfm`, and `mask0nocc.png`. The loader reads both directories and the evaluation script scores the labeled training scenes. |
| ETH3D | Each `two_view_training/<scene>/` contains `im0.png` and `im1.png`. Each matching `two_view_training_gt/<scene>/` contains `disp0GT.pfm` and `mask0nocc.png`. |
| Fire Stereo | Use separate directories for left images, right images, and 2D `.npy` disparity maps. The script sorts each directory independently and pairs files by index. Use the same number of files and matching sort order in all three directories. |

## Training

### 1. Pretrain on Scene Flow

```bash
python train_sceneflow.py --model CAMS_FGEAR \
  --datapath /path/to/SceneFlow \
  --trainlist ./filenames/sceneflow_train.txt \
  --testlist ./filenames/sceneflow_test.txt \
  --epochs 20 --batch_size 4 --test_batch_size 4 \
  --logdir ./exp/sceneflow/first
```

For two-stage pretraining, initialize the second stage with the checkpoint from the first stage before fine-tuning on KITTI.

```bash
python train_sceneflow.py --model CAMS_FGEAR \
  --datapath /path/to/SceneFlow \
  --epochs 20 --batch_size 4 --test_batch_size 4 \
  --loadckpt ./exp/sceneflow/first/checkpoint_000019.ckpt \
  --logdir ./exp/sceneflow/second
```

### 2. Fine-tune on KITTI

Set `--datapath_12` and `--datapath_15` to the two dataset roots that contain their respective `training/` directories. If you ran one stage of Scene Flow pretraining, use `./exp/sceneflow/first/checkpoint_000019.ckpt` in the command below.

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

The default KITTI training list includes all 20 samples in the validation list. To evaluate on a held-out set, remove these samples from the training list and pass the revised list with `--trainlist`.

The training scripts write TensorBoard logs and `checkpoint_XXXXXX.ckpt` files to `--logdir`. Adjust the batch sizes to available GPU memory. Use `--loadckpt` to initialize from existing model weights. Use `--resume` with the same log directory to restore the model, optimizer, and training progress from its latest checkpoint.

## Evaluation and Visualization

Set `--loadckpt` to a checkpoint for the selected model. The examples below use a KITTI fine-tuned checkpoint for KITTI and a Scene Flow checkpoint for cross-dataset evaluation.

```bash
# KITTI 2015. For KITTI 2012, use --kitti 2012 and change the data path.
python test_kitti.py --model CAMS_FGEAR --kitti 2015 \
  --datapath /path/to/KITTI2015/training \
  --loadckpt /path/to/kitti.ckpt --savepath ./demo/kitti2015

# Middlebury v3 at half resolution
python test_mid.py --model CAMS_FGEAR --resolution H \
  --datapath /path/to/Middlebury --loadckpt /path/to/sceneflow.ckpt

# ETH3D low-resolution two-view
python test_eth3d.py --model CAMS_FGEAR \
  --datapath /path/to/ETH3D --loadckpt /path/to/sceneflow.ckpt

# Fire Stereo
python test_fire.py --model CAMS_FGEAR \
  --limg_path /path/to/fire/left --rimg_path /path/to/fire/right \
  --disp_gt_path /path/to/fire/disparity \
  --loadckpt /path/to/sceneflow.ckpt --savepath ./demo/fire
```

These scripts use disparity ground truth to compute metrics and save colorized disparity maps. KITTI and Fire Stereo write to `--savepath`. Middlebury and ETH3D write to `./demo/middlebury/` and `./demo/ETH3D/`, respectively. The Scene Flow training script computes EPE, D1, and threshold-based bad-pixel rates at the end of each epoch.

Qualitative results are available for [Scene Flow](./figs/scene_flow_comp.png), [KITTI](./figs/kitti_comp.png), and [cross-dataset generalization](./figs/gen_comp.png).

## Repository Structure

| Path | Contents |
| --- | --- |
| [models/](./models/) | CGI-Stereo baseline, CAMS-FGEAR, and training losses |
| [datasets/](./datasets/) | Data loading, disparity decoding, and augmentation |
| [filenames/](./filenames/) | Scene Flow and KITTI sample lists |
| [utils/](./utils/) | Evaluation metrics, logging, and visualization |
| [figs/](./figs/) | Architecture diagrams and qualitative results |

## Citation and License

This project builds on CGI-Stereo by Gangwei Xu, Huan Zhou, and Xin Yang. Please cite the original paper when using the baseline or its implementation. [Upstream repository](https://github.com/gangweix/CGI-Stereo) · [Paper](https://arxiv.org/abs/2301.02789)

```bibtex
@article{xu2023cgi,
  title   = {CGI-Stereo: Accurate and Real-Time Stereo Matching via Context and Geometry Interaction},
  author  = {Xu, Gangwei and Zhou, Huan and Yang, Xin},
  journal = {arXiv preprint arXiv:2301.02789},
  year    = {2023}
}
```

CGI-Stereo is distributed under the MIT License. Retain the upstream copyright and license notices when redistributing upstream code or its modifications. This repository’s own license is currently unspecified. Each dataset is subject to its own terms. [Upstream license](https://github.com/gangweix/CGI-Stereo/blob/main/LICENSE)
