# U-Net：基于 PyTorch 的图像语义分割复现

本仓库为基于 PyTorch 的 U-Net 图像语义分割复现项目，主要面向 Kaggle 的 Carvana Image Masking Challenge 车辆分割任务。项目参考开源仓库 `milesial/Pytorch-UNet` 的代码结构与实现方式，在原有训练、预测和模型保存流程基础上，补充了验证集指标评估脚本 `eval_metrics.py`，用于输出 Validation Loss、Foreground Dice、Foreground IoU 和 Pixel Accuracy 等结果。

参考仓库：

```text
https://github.com/milesial/Pytorch-UNet
```

本实验任务为车辆前景与背景的二分类语义分割。模型输入为 RGB 车辆图像，输出为像素级车辆分割掩膜。实验中使用的数据集为 Carvana Image Masking Challenge，并从头开始训练 U-Net 模型，不使用官方提供的预训练权重。

## 目录

* [Quick start](#quick-start)

  * [Without Docker](#without-docker)
  * [With Docker](#with-docker)
* [Description](#description)
* [Usage](#usage)

  * [Docker](#docker)
  * [Training](#training)
  * [Evaluation](#evaluation)
  * [Prediction](#prediction)
* [Weights & Biases](#weights--biases)
* [Model](#model)
* [Data](#data)
* [Evaluation Results](#evaluation-results)
* [Repository Structure](#repository-structure)

## Quick start

### Without Docker

1. 安装 CUDA。

2. 安装 PyTorch。

3. 安装项目依赖：

```bash
pip install -r requirements.txt
```

4. 准备 Carvana 数据集。图像和掩膜应分别放置在：

```text
data/imgs/
data/masks/
```

5. 开始训练：

```bash
python train.py --amp
```

本实验中采用了如下训练参数：

```bash
python train.py --epochs 50 --batch-size 4 --learning-rate 1e-4 --scale 0.5 --validation 20 --classes 2 --amp
```

### With Docker

仓库中保留了 Dockerfile。如果本机已安装 Docker 和 NVIDIA Container Toolkit，可使用 Docker 方式运行项目。

```bash
docker build -t pytorch-unet .
docker run --rm --gpus all -it pytorch-unet
```

进入容器后，可按照数据集目录要求放置数据，并运行训练命令。

## Description

U-Net 是一种经典的编码器—解码器结构语义分割网络，最初主要用于生物医学图像分割任务。其整体结构呈对称的 U 形：编码路径通过卷积和下采样提取深层语义特征，解码路径通过上采样逐步恢复图像空间分辨率。

U-Net 的关键设计是跳跃连接。跳跃连接将编码器中浅层、高分辨率的特征图与解码器中对应尺度的特征图进行拼接，使模型既能够利用深层语义信息，也能够保留目标边缘和空间细节。因此，U-Net 在像素级分割任务中具有较好的边界恢复能力和较高的分割精度。

本项目使用 Carvana Image Masking Challenge 数据集进行复现。该任务要求将车辆主体从背景中分割出来，属于二分类语义分割任务。由于 Carvana 图像分辨率较高，实验中使用 `scale=0.5` 对输入图像进行缩放，并使用 `--amp` 开启混合精度训练，以降低显存占用并提高训练效率。

## Usage

说明：本实验使用 Python 3.9、PyTorch、CUDA 和 NVIDIA RTX 3060 进行训练与测试。

### Docker

如需使用 Docker，可先构建镜像：

```bash
docker build -t pytorch-unet .
```

然后运行：

```bash
docker run --rm --gpus all -it pytorch-unet
```

### Training

查看训练脚本参数：

```bash
python train.py -h
```

主要参数包括：

```text
--epochs, -e          训练轮数
--batch-size, -b      批次大小
--learning-rate, -l   学习率
--load, -f            加载已有模型权重
--scale, -s           输入图像缩放比例
--validation, -v      验证集比例
--amp                 使用混合精度训练
--bilinear            使用双线性上采样
--classes, -c         输出类别数
```

基础训练方式：

```bash
python train.py --amp
```

本实验采用的训练命令为：

```bash
python train.py --epochs 50 --batch-size 4 --learning-rate 1e-4 --scale 0.5 --validation 20 --classes 2 --amp
```

其中，`--classes 2` 表示模型输出背景和车辆前景两个类别。实验中将数据集按照 8:2 的比例划分为训练集和验证集，输入图像缩放比例为 0.5，批次大小设置为 4，共训练 50 轮。

在当前 `--classes 2` 设置下，`train.py` 中实际采用 `CrossEntropyLoss` 与多类别 Dice loss 的组合形式。`CrossEntropyLoss` 用于完成像素级多类别分类监督，多类别 Dice loss 用于提高预测掩膜与真实掩膜之间的区域重合程度。只有当 `n_classes == 1` 时，代码才会使用 `BCEWithLogitsLoss` 与二分类 Dice loss。

若需要在已有训练结果基础上继续训练，可加载某一轮保存的 checkpoint，例如：

```bash
python train.py --load checkpoints/checkpoint_epoch50.pth --epochs 2 --batch-size 4 --learning-rate 1e-6 --scale 0.5 --validation 20 --classes 2 --amp
```

训练完成后，模型权重会保存到：

```text
checkpoints/
```

`train.py` 默认按轮次保存模型文件，命名形式为：

```text
checkpoint_epoch{epoch}.pth
```

因此，最终模型文件并不会自动命名为 `unet.pth`。若需要统一模型名称，可以在训练完成后手动将最终 checkpoint 重命名或复制为 `unet.pth`，例如：

```powershell
Copy-Item checkpoints\checkpoint_epoch50.pth checkpoints\unet.pth
```

### Evaluation

原仓库中提供了 `evaluate.py` 用于验证 Dice score。本仓库额外添加了 `eval_metrics.py`，用于输出更完整的评估指标，包括：

```text
Validation Loss
Foreground Dice
Foreground IoU
Pixel Accuracy
```

若使用训练默认保存的最终 checkpoint，可运行：

```bash
python eval_metrics.py --model checkpoints/checkpoint_epoch50.pth --scale 0.5 --validation 20 --classes 2 --batch-size 1 --amp
```

若已经将最终 checkpoint 重命名或复制为 `unet.pth`，则可以运行：

```bash
python eval_metrics.py --model checkpoints/unet.pth --scale 0.5 --validation 20 --classes 2 --batch-size 1 --amp
```

### Prediction

训练完成并保存模型后，可使用 `predict.py` 对单张图像进行预测。若使用默认保存的 checkpoint，可运行：

```bash
python predict.py --model checkpoints/checkpoint_epoch50.pth --input data/imgs/example.jpg --output result.png --scale 0.5 --classes 2
```

若已经将最终 checkpoint 重命名或复制为 `unet.pth`，也可以运行：

```bash
python predict.py --model checkpoints/unet.pth --input data/imgs/example.jpg --output result.png --scale 0.5 --classes 2
```

预测多张图片：

```bash
python predict.py --model checkpoints/checkpoint_epoch50.pth --input image1.jpg image2.jpg --output output1.png output2.png --scale 0.5 --classes 2
```

预测结果为车辆前景分割掩膜。

## Weights & Biases

原始 `milesial/Pytorch-UNet` 项目中使用 Weights & Biases 记录训练过程，包括 loss 曲线、验证曲线、权重直方图、梯度直方图以及预测掩膜等内容。

本实验为了简化本地复现流程，对训练脚本中的 wandb 相关代码进行了移除或关闭。因此，本仓库默认不依赖 Weights & Biases，不会自动上传训练日志。训练过程中的 loss、验证指标和 checkpoint 保存信息会直接输出在终端中。

若需要保存终端日志，可使用如下方式：

```bash
python train.py --epochs 50 --batch-size 4 --learning-rate 1e-4 --scale 0.5 --validation 20 --classes 2 --amp > train_log.txt
```

## Model

本项目使用标准 U-Net 网络结构，并基于 Carvana 数据集从头开始训练模型。

与原始 `milesial/Pytorch-UNet` 仓库不同，本实验未使用官方提供的 Carvana 预训练模型，也未通过 `torch.hub` 加载任何预训练权重。所有实验结果均来自自行训练得到的模型。

训练过程中，模型权重默认保存为：

```text
checkpoints/checkpoint_epoch{epoch}.pth
```

若需要统一命名，可在训练完成后将最终 checkpoint 手动重命名或复制为：

```text
checkpoints/unet.pth
```

当前 GitHub 仓库未直接上传模型权重文件。由于模型权重文件较大，不建议直接提交到 GitHub 仓库，可通过 GitHub Releases 单独上传。

## Data

Carvana 数据集可从 Kaggle 获取。

数据目录应组织为：

```text
data/
├── imgs/
│   ├── xxx_01.jpg
│   ├── xxx_02.jpg
│   └── ...
└── masks/
    ├── xxx_01_mask.gif
    ├── xxx_02_mask.gif
    └── ...
```

其中：

```text
data/imgs/   存放 RGB 原始车辆图像
data/masks/  存放对应的黑白二值分割掩膜
```

对于 Carvana 数据集，图像通常为 RGB 格式，mask 为黑白二值图。需要保证图像和掩膜文件名一一对应，例如：

```text
data/imgs/0cdf5b5d0ce1_01.jpg
data/masks/0cdf5b5d0ce1_01_mask.gif
```

注意：`data/imgs/` 和 `data/masks/` 文件夹中不应包含子文件夹或无关文件，否则可能导致数据读取错误。

由于数据集体积较大，本仓库不直接上传完整数据集。请自行下载 Carvana 数据集，并按照上述目录结构放置。

不建议上传到 GitHub 的内容包括：

```text
data/imgs/
data/masks/
train_hq.zip
train_masks.zip
```

## Evaluation Results

本实验使用自行训练得到的 U-Net 模型在 Carvana 验证集上进行评估，结果如下：

| Metric          |    Value |
| --------------- | -------: |
| Validation Loss | 0.016871 |
| Foreground Dice | 0.990218 |
| Foreground IoU  | 0.980626 |
| Pixel Accuracy  | 0.995902 |

从评估结果可以看出，模型在验证集上的分割效果较好。Validation Loss 为 0.016871，说明模型整体预测误差较低；Foreground Dice 达到 0.990218，表明预测车辆前景区域与真实标注区域高度重合；Foreground IoU 达到 0.980626，进一步说明模型对车辆区域的定位和边界分割较为准确；Pixel Accuracy 达到 0.995902，表示整体像素分类准确率约为 99.59%。

从可视化预测结果来看，模型能够较完整地分割车辆主体区域，对不同视角和不同颜色车辆均具有较好的适应能力。在轮毂空隙、阴影区域、车身与背景颜色接近等细节场景中，仍可能出现少量边界误差。

## Repository Structure

本仓库主要包含以下内容：

```text
.
├── .github/
├── scripts/
├── unet/
├── utils/
├── checkpoints/
├── Dockerfile
├── LICENSE
├── README.md
├── evaluate.py
├── eval_metrics.py
├── hubconf.py
├── predict.py
├── requirements.txt
└── train.py
```

其中，`data/` 仅作为本地数据目录使用，不建议上传完整数据集。`checkpoints/` 用于保存模型权重，模型文件过大，通过 GitHub Releases 发布，而不是直接提交到仓库。

当前仓库未上传预测结果图，因此根目录中不列出 `results/`。若后续需要展示预测可视化结果，可新建 `results/` 目录，并在其中添加 `README.md` 或预测示例图片。

建议上传的主要内容：

```text
README.md
requirements.txt
train.py
predict.py
evaluate.py
eval_metrics.py
hubconf.py
Dockerfile
LICENSE
scripts/
unet/
utils/
checkpoints/README.md
.gitignore
```

不建议上传的内容：

```text
data/imgs/
data/masks/
train_hq.zip
train_masks.zip
logs/
wandb/
__pycache__/
*.pyc
LightGPT_backup/
临时 checkpoint 文件
模型权重文件（可通过 GitHub Releases 单独上传）
```
