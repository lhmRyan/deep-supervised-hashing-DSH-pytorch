# Deep Supervised Hashing · PyTorch

这是 [原 Caffe DSH 仓库](https://github.com/lhmRyan/deep-supervised-hashing-DSH)（源版本 `631901f82e2ab031fbac33f914a5b08ef8e21d57`）的 PyTorch 迁移。它包含 CIFAR-10 和 NUS-WIDE 的训练、变更哈希位数的微调、哈希码提取，以及基于汉明距离的检索评估。不需要编译 Caffe、构建 LMDB 或运行 MATLAB。

## 安装

在本目录运行（建议 Python 3.10 或更新版本）：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

纯 CPU 环境可先执行 `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`，再安装其余依赖。默认自动选择 CUDA 或 CPU；可以用 `--device cpu` 或 `--device cuda:0` 指定。CPU 下可以用 `--threads 4` 限制线程，也可以加 `--channels-last` 尝试加速卷积。

## CIFAR-10

```bash
# 训练 12 位模型。已有 torchvision 版 CIFAR-10 时可去掉 --download。
python -m dsh train --dataset cifar10 --root data --download --output runs/cifar12.pt

# 提取测试集的实数值和二值哈希码
python -m dsh extract --checkpoint runs/cifar12.pt --root data --output runs/cifar_test.npz

# 测试集内检索（排除查询图片自身）
python -m dsh eval --query runs/cifar_test.npz --exclude-self --output runs/cifar_metrics.json

# 用已有模型的特征层初始化并微调一个 24 位哈希层
python -m dsh train --dataset cifar10 --root data --init runs/cifar12.pt \
  --bits 24 --output runs/cifar24.pt
```

只想先验证训练命令时，可以加 `--steps 5 --batch-size 16 --log-every 1`。原版 LMDB 路径按数据集顺序构建批次；如果想使用原仓库可选的在线类别均衡采样，可以加 `--balance-classes 10`，例如默认每批 200 张中取每类 20 张。已有 JPG 与单标签清单时，训练和提取也可分别通过 `--train-list` 和 `--list` 加载；每行格式为 `相对图片路径 类别编号`。

### 按原配置在 NVIDIA GPU 上完整训练

先按 [PyTorch 安装页](https://pytorch.org/get-started/locally/)选择 CUDA 版本，并确认 `python -c "import torch; print(torch.cuda.is_available())"` 输出 `True`。在项目根目录执行：

```text
python train_cifar10_full_gpu.py --gpu 0
```

脚本使用官方 50,000 / 10,000 划分，从随机初始化训练 12 位模型。训练 70,000 步（280 轮），每批 200 张，基础学习率为 `0.001`，在第 60,000 和 65,000 次更新完成后各降低到原来的 1/10。每 2,000 步计算 100 批测试损失（每批 100 张），每 10,000 步保存模型。结束后自动导出测试集哈希码，并同时计算包含自身（原仓库口径）和排除自身的指标。文件保存在 `runs/cifar10_full_gpu`。可用 `--data` 指定已有数据目录，用 `--no-download` 关闭下载；指定的 GPU 不可用时脚本会退出。

要用测试集查询训练集，可额外提取训练集，然后在评估时传两个文件：

```bash
python -m dsh extract --checkpoint runs/cifar12.pt --root data --split train --output runs/cifar_train.npz
python -m dsh eval --query runs/cifar_test.npz --database runs/cifar_train.npz
```

## NUS-WIDE

准备图片和上游仓库的 `NUS/train.txt`、`NUS/test.txt`。清单的每行是一张图片及其 21 个 `0/1` 标签，路径相对于对应的 `--root` 图片目录。图片本身不包含在本项目里。

```bash
git clone https://github.com/lhmRyan/deep-supervised-hashing-DSH.git dsh-caffe
python -m dsh train --dataset nuswide --root /path/to/NUS/Train \
  --train-list dsh-caffe/NUS/train.txt --output runs/nus12.pt
python -m dsh extract --checkpoint runs/nus12.pt --root /path/to/NUS/Test \
  --list dsh-caffe/NUS/test.txt --output runs/nus_test.npz
python -m dsh eval --query runs/nus_test.npz --exclude-self
```

CIFAR-10 的正样本对属于同一类；NUS-WIDE 的正样本对至少共享一个标签。NUS 默认按上游训练配置使用 12 位；原 MATLAB 示例里 `nbit = 128` 与训练配置不同，这里导出会自动读取 checkpoint 的位数。需要训练 128 位时传 `--bits 128`。

## 与 Caffe 对齐的行为

- 网络保留 3 层卷积、带边界窗口的池化、空间 LRN、500 维全连接层和线性哈希层。默认损失间隔为 `2 × bits`，量化惩罚权重为 `0.01`。保留了原 Caffe 损失的反向缩放和边界子梯度；`--autograd-loss` 则直接对前向公式求导。
- 原仓库的逐像素均值已转换并随项目附带。官方 CIFAR 数据沿用原二进制转换器的 RGB 通道顺序；图片清单使用 BGR。NUS-WIDE 仍缩放至 64×64，但由 Pillow 解码和缩放，像素值可能与 Caffe/OpenCV 略有差异。随机数序列也不会与 Caffe 完全相同。
- 原版训练默认步数为 CIFAR-10 70,000、NUS-WIDE 150,000；微调默认 30,000，并使用新哈希层的学习率倍率。`.pt` 保存模型参数，支持提取和重新初始化微调；不直接读取历史 `.caffemodel` 或恢复 optimizer 状态。
- `.npz` 包含 `codes`（实数输出）、`binary`（0/1，0 阈值归入 1）和 `labels`。加 `extract --legacy-dir <目录>` 可同时导出原 MATLAB 脚本读取的 `code.dat` 和 `label.dat`。
- 评估输出全排序 mAP、Precision@K 和固定召回点的精度。距离相同按库中顺序排列，无相关项的查询计零。单文件评估默认包含查询自身，和上游 `test_map.m` 一样；测量去除自身后的结果用 `--exclude-self`。

```bash
python -m unittest discover -s tests -v
```

论文：Haomiao Liu, Ruiping Wang, Shiguang Shan, Xilin Chen. *Deep Supervised Hashing for Fast Image Retrieval*. CVPR 2016.

---

## English Version

This project is a PyTorch port of the [original Caffe DSH repository](https://github.com/lhmRyan/deep-supervised-hashing-DSH) at commit `631901f82e2ab031fbac33f914a5b08ef8e21d57`. It supports training on CIFAR-10 and NUS-WIDE, fine-tuning for a different hash length, extracting hash codes, and evaluating retrieval by Hamming distance. You do not need to build Caffe, create LMDB databases, or run MATLAB.

### Installation

Run the following commands from the project directory (Python 3.10 or later is recommended):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For a CPU-only setup, you can first run `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`, then install the remaining dependencies. The device is selected automatically by default; use `--device cpu` or `--device cuda:0` to specify one. On CPU, use `--threads 4` to limit the number of threads, or try `--channels-last` to speed up convolutions.

### CIFAR-10

```bash
# Train a 12-bit model. Omit --download if you already have torchvision's CIFAR-10 data.
python -m dsh train --dataset cifar10 --root data --download --output runs/cifar12.pt

# Extract real-valued outputs and binary hash codes for the test set.
python -m dsh extract --checkpoint runs/cifar12.pt --root data --output runs/cifar_test.npz

# Evaluate retrieval within the test set, excluding each query image itself.
python -m dsh eval --query runs/cifar_test.npz --exclude-self --output runs/cifar_metrics.json

# Reuse the feature layers from an existing model and fine-tune with a new 24-bit hash layer.
python -m dsh train --dataset cifar10 --root data --init runs/cifar12.pt \
  --bits 24 --output runs/cifar24.pt
```

To check that the training command works, add `--steps 5 --batch-size 16 --log-every 1`. The original LMDB pipeline forms batches in dataset order. To use the optional online class-balanced sampling from the original repository, add `--balance-classes 10`. For example, with the default batch size of 200, each batch contains 20 images per class. If you already have JPG files and a single-label manifest, use `--train-list` for training or `--list` for extraction. Each line has the format `relative_image_path class_id`.

#### Full training on an NVIDIA GPU with the original configuration

Use the [PyTorch installation page](https://pytorch.org/get-started/locally/) to choose a CUDA build, and check that `python -c "import torch; print(torch.cuda.is_available())"` prints `True`. Then run this command from the project root:

```text
python train_cifar10_full_gpu.py --gpu 0
```

The script uses the official 50,000/10,000 split and trains a 12-bit model from random initialization for 70,000 steps (280 epochs), with 200 images per batch. The initial learning rate is `0.001` and is divided by 10 after the 60,000th and 65,000th updates. Every 2,000 steps, the script computes test loss over 100 batches of 100 images each. It saves a checkpoint every 10,000 steps. After training, it exports the test set hash codes and reports retrieval metrics both with self-matches included (as in the original repository) and with them excluded. Outputs are saved to `runs/cifar10_full_gpu`. Use `--data` to point to an existing dataset directory and `--no-download` to disable downloads. The script exits if the specified GPU is unavailable.

To query the training set with test images, extract the training set codes as well and pass both files to the evaluation command:

```bash
python -m dsh extract --checkpoint runs/cifar12.pt --root data --split train --output runs/cifar_train.npz
python -m dsh eval --query runs/cifar_test.npz --database runs/cifar_train.npz
```

### NUS-WIDE

Prepare the images and the upstream `NUS/train.txt` and `NUS/test.txt` manifests. Each line contains an image path followed by 21 binary labels (`0` or `1`). Image paths are relative to the corresponding `--root` directory. The images are not included in this project.

```bash
git clone https://github.com/lhmRyan/deep-supervised-hashing-DSH.git dsh-caffe
python -m dsh train --dataset nuswide --root /path/to/NUS/Train \
  --train-list dsh-caffe/NUS/train.txt --output runs/nus12.pt
python -m dsh extract --checkpoint runs/nus12.pt --root /path/to/NUS/Test \
  --list dsh-caffe/NUS/test.txt --output runs/nus_test.npz
python -m dsh eval --query runs/nus_test.npz --exclude-self
```

On CIFAR-10, positive pairs belong to the same class. On NUS-WIDE, positive pairs share at least one label. NUS-WIDE uses 12 bits by default, following the upstream training configuration. The original MATLAB example sets `nbit = 128`, which differs from that configuration. The extraction command reads the bit length from the checkpoint. To train a 128-bit model, pass `--bits 128`.

### Compatibility with the original Caffe implementation

- The network retains three convolutional layers, pooling with partial windows at the boundaries, spatial local response normalization (LRN), a 500-dimensional fully connected layer, and a linear hash layer. The default loss margin is `2 × bits`, and the quantization penalty weight is `0.01`. The port preserves the original Caffe gradient scaling and subgradients at boundary points. Use `--autograd-loss` to differentiate the forward loss formula directly.
- The original per-pixel means have been converted and are included in the project. The official CIFAR data preserves the original binary converter's RGB channel order; the image manifest pipeline uses BGR. NUS-WIDE images are resized to 64×64, but Pillow handles decoding and resizing, so pixel values can differ slightly from Caffe/OpenCV. The random number sequences also differ from Caffe's.
- The default training schedules run for 70,000 steps on CIFAR-10 and 150,000 on NUS-WIDE. Fine-tuning defaults to 30,000 steps and applies a learning rate multiplier to the new hash layer. The `.pt` checkpoints save model parameters for extraction or for initializing a new fine-tuning run. They do not directly load older `.caffemodel` files or restore optimizer state.
- Each `.npz` file contains `codes` (real-valued outputs), `binary` (0/1 codes, with zero mapped to 1), and `labels`. Use `extract --legacy-dir <directory>` to also export `code.dat` and `label.dat` for the original MATLAB scripts.
- Evaluation reports mAP over the full ranking, Precision@K, and precision at fixed recall points. Tied distances are ordered by database order, and queries with no relevant items receive a score of zero. Single-file evaluation includes each query image itself by default, as in the upstream `test_map.m`. Use `--exclude-self` to evaluate without self-matches.

```bash
python -m unittest discover -s tests -v
```

Paper: Haomiao Liu, Ruiping Wang, Shiguang Shan, and Xilin Chen. *Deep Supervised Hashing for Fast Image Retrieval*. CVPR 2016.
