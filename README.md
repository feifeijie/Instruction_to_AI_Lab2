# 黄浦江的两种画法

**基于 PyTorch 的图像风格迁移对照与诊断工具**

[离线演示](江上对照.html) · [快速开始](#快速开始) · [基准结果](#基准结果) · [完整复现](#完整复现) · [代码与数据](#代码与数据) · [来源与署名](#来源与署名)

把黄浦江照片转成浮世绘，浪纹为什么会出现在天上？本项目用同一组照片比较 **CycleGAN** 的单次前向生成和**神经风格迁移（NST）** 的逐图优化。除了比较生成时间与风格距离，还可以沿着船窗、天际线和江面检查笔触落在了哪里。

| 原片 | CycleGAN · 预训练生成器 | NST · 180 步像素优化 |
| :---: | :---: | :---: |
| [<img src="inputs/city.jpg" width="280" alt="黄浦江游船原片">](inputs/city.jpg) | [<img src="results/city_ukiyoe_gan.png" width="280" alt="浮世绘生成器保留了船窗，天空出现竖向暗痕">](results/city_ukiyoe_gan.png) | [<img src="results/city_ukiyoe_nst.png" width="280" alt="以神奈川冲浪里为参考，弯曲浪纹延伸到天空">](results/city_ukiyoe_nst.png) |
| [<img src="inputs/alt.jpg" width="280" alt="东方明珠与浦东天际线原片">](inputs/alt.jpg) | [<img src="results/alt_monet_gan.png" width="280" alt="莫奈生成器输出，塔身和岸线轮廓清晰">](results/alt_monet_gan.png) | [<img src="results/alt_monet_nst.png" width="280" alt="以日出·印象为参考，天空和建筑带有细碎色点">](results/alt_monet_nst.png) |

上排为游船与浮世绘，下排为东方明珠与莫奈。点击缩略图可查看原文件。两种方法共用相同的照片输入，CycleGAN 按画风选择预训练权重，NST 直接以一幅画的特征为目标。项目只运行推理和像素优化，未重新训练模型。

## 快速开始

### 浏览离线演示

完整解压后，用浏览器打开 [江上对照.html](江上对照.html)。页面通过相对路径加载本地图片，无需启动服务或连接网络。选择场景后拖动分界线，左右画面会保持在相同位置。

| 想观察的现象 | 场景与预设 | 观察位置 |
| --- | --- | --- |
| 风格纹理覆盖了哪些细节 | 江上游船 → **浮世绘** | 先看船舱窗格，再沿楼顶向上移到天空 |
| 平滑处理是否适合另一张照片 | 江上游船、暮色浦东 → **压低暗痕** | 比较游船上方的留白和暮色图里塔旁的云 |
| 分区后笔触如何变化 | 东方明珠 → **交换目标** → **沿轮廓分区** | 观察浪纹的去向，再看塔尖和天际线附近的亮边 |

### 离线核对数据

在本文件所在目录运行下列命令。只需 Python 标准库，无需安装 PyTorch 或下载权重。

```bash
python check_report.py
```

脚本读取 [results/](results/) 下的 CSV，核对 256 条损失记录、64 个梯度记录点及各组区域测量。成功时最后一行以 `CSV 复核通过` 开头，退出码为 `0`。这一步核对已存数据之间的关系，完整生成与逐文件校验见[完整复现](#完整复现)。

> **发行内容**　完整目录包含 150 张 PNG、23 份 CSV 和 1 份环境记录。精简 ZIP 保留 8 张主结果 PNG、全部 CSV 与环境记录，并用 `previews/` 下的 WebP 提供其余演示画面。两种版本都能离线观看和核对 CSV。请保留配套的 HTML 与图片目录，测量时使用无损输出或原始记录。

## 基准结果

两张照片均缩放至 640 × 480。数值按 **CycleGAN / NST** 排列，点击 GAN 或 NST 可查看对应的输出。耗时来自同一台 RTX 4060 Laptop GPU，CycleGAN 取预热后 10 次同步计时的中位数，NST 记录一次 180 步优化。两者均排除文件读写。

| 照片与风格 | 查看输出 | 主体细节 E ↑ | 风格距离 D ↓ | 单图耗时（秒） |
| --- | --- | ---: | ---: | ---: |
| 游船 · 莫奈 | [GAN](results/city_monet_gan.png) / [NST](results/city_monet_nst.png) | 0.922 / 0.695 | 0.0617 / 0.0170 | 0.123 / 10.950 |
| 游船 · 浮世绘 | [GAN](results/city_ukiyoe_gan.png) / [NST](results/city_ukiyoe_nst.png) | 0.821 / 0.762 | 0.0988 / 0.0456 | 0.123 / 10.834 |
| 东方明珠 · 莫奈 | [GAN](results/alt_monet_gan.png) / [NST](results/alt_monet_nst.png) | 0.971 / 0.840 | 0.0712 / 0.0227 | 0.129 / 12.102 |
| 东方明珠 · 浮世绘 | [GAN](results/alt_ukiyoe_gan.png) / [NST](results/alt_ukiyoe_nst.png) | 0.870 / 0.840 | 0.1012 / 0.0377 | 0.128 / 11.771 |

数据来自 [metrics.csv](results/metrics.csv) 和 [timings.csv](results/timings.csv)。E 比较原片与输出在船身或塔身的亮度梯度，D 衡量输出与指定画作的纹理差异。D 的参照画同时参与了 NST 优化，因此需要再换画检验。

**评价条件会改变排序。** 固定八张输出，把计算 E 时的平滑尺度从 1 像素调到 3 像素，CycleGAN 领先的组合从 4 组变成 1 组。另换四幅未参与本次优化的画作评估 D，NST 在 8 次比较中有 6 次距离更小，两次反转都来自《骏州江尻》。详见[尺度扫描](results/scale.csv)与[参考画对照](results/reference.csv)。

### 从画面定位问题

| 问题 | 控制变量与结果 | 记录 |
| --- | --- | --- |
| 只改左侧天空，右侧为何也变了？ | 对游船照做局部平滑，远端输入像素不变，生成结果的远端平均绝对差为 4.332。固定 23 层实例归一化的原片统计量后，差值降至 0，近端仍有变化。 | [归一化对照](results/norm_control.csv) · [分段开关](results/anatomy/groups.csv) |
| 选择性平滑能稳定减少暗痕吗？ | 游船天空框的暗点率从 6.28% 降至 0，暮色浦东却从 4.43% 升至 4.61%。扣除与主体框重叠的 18 列后，暮色图仍多出 17 个暗点。 | [跨场景测量](results/transfer.csv) · [逐框计数](results/anatomy/counts.csv) |
| 浪纹能限制在江面吗？ | 游船照采用矩形分区后，主天空框暗点率从 26.44% 降至 0.38%。只交换天空与江面的参考区域，暗点率回升至 31.24%。 | [分区对照](results/regions/evaluation.csv) |
| 接缝变淡就说明边缘更自然吗？ | 沿轮廓分区后再柔化边界，原矩形接缝两侧的暗点率差从 0.41 降至 0.20 个百分点，两侧暗点总数却从 4 增至 18。新的屋顶边缘还需单独测量。 | [接缝计数](results/regions/boundary.csv) · [屋顶亮度](results/regions/roof.csv) |

这些结果适用于所列照片、模型和测量区域。天空框和轮廓由人工指定，区域实验只覆盖两张主图。暗点率只统计局部深色纹理，无法区分云、笔触和伪影。同一幅图的多次取样不能扩大独立样本量。

## 完整复现

只想处理一张照片时，完成环境配置后可直接使用[单图推理示例](#单图推理)。复现全部基准则需要四份权重，由运行脚本自动管理。

### 配置环境

[基准环境](results/environment.json)使用 Windows 11、Python 3.12.14、PyTorch 2.7.1、torchvision 0.22.1 和 CUDA 12.8。以下命令在工程根目录的 PowerShell 中执行，假定 `python` 已指向 Python 3.12。若使用 Conda，可先创建并激活 Python 3.12 环境，跳过前两行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# NVIDIA GPU 与 CUDA 12.8 环境执行此行，CPU 环境跳过
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

若系统限制 PowerShell 激活脚本，可直接以 `.\.venv\Scripts\python.exe` 替代后续命令中的 `python`。程序优先使用 CUDA，不可用时回退到 CPU。绘图建议安装微软雅黑、黑体或 Noto Sans CJK SC。

### 生成与验证

```powershell
python reproduce.py --out repeat
python check_report.py --out repeat
python verify.py repeat
```

1. [reproduce.py](reproduce.py) 按顺序执行 19 个阶段，将无损图像、指标和图表写入 `repeat/`。默认输出也是该目录。已有同名文件会被覆盖，保留多次运行时请分别指定 `--out`。脚本拒绝向 `results/` 及其子目录写入。
2. [check_report.py](check_report.py) 读取新生成的 CSV。检查包含固定条件下的数值和排序断言，替换照片或参数后应按新设计调整预期。
3. [verify.py](verify.py) 以**位置参数**接收输出目录，对照 [reproduction.csv](records/reproduction.csv) 检查 173 个文件的 SHA-256，跳过 `timings.csv`。原始两次同机运行的非计时文件全部一致，完全匹配时显示 `Mismatches: []`。

首次完整运行会下载四份权重，共约 713 MB，后续复用缓存。默认查找 `../weights/`。若该目录不存在，且 `../../weights/` 中已有全部四份文件，则复用后者。离线部署时可预先准备下列文件并指定 `--weights`。下载地址和完整 SHA-256 见 [reproduce.py](reproduce.py) 的 `assets`。

| 文件名 | 用途 |
| --- | --- |
| `style_monet.pth`、`style_ukiyoe.pth` | CycleGAN 的两个预训练生成器 |
| `vgg19-dcbb9e9d.pth` | NST 的内容与风格特征 |
| `resnet18-f37072fd.pth` | 独立计算内容相似度和风格距离 |

### 单图推理

<details>
<summary><strong>展开 Python 示例，使用一个生成器处理自己的照片</strong></summary>

安装依赖后，准备经过校验的 `style_ukiyoe.pth`。将以下代码另存为根目录的 `demo.py`，按实际位置修改 `weights` 和 `source`，运行 `python demo.py`。示例在 CPU 上前向计算一次，将画面居中裁为 4∶3 并输出 `stylized.png`。切换到莫奈风格只需换用 `style_monet.pth`。

```python
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_pil_image, to_tensor

from src.models import load_generator

weights = Path("../weights/style_ukiyoe.pth")
source = Path("inputs/city.jpg")
model = load_generator(weights)

with Image.open(source) as image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    frame = ImageOps.fit(rgb, (640, 480), method=Image.Resampling.LANCZOS)
    x = to_tensor(frame).unsqueeze(0)

with torch.inference_mode():
    y = (model(2 * x - 1) + 1) / 2
    pixels = y[0].clamp(0, 1).mul(255).round().byte()

to_pil_image(pixels).save("stylized.png")
```

该示例只生成图片。测量新场景时，需要在新图上重新标定主体、天空和云层位置，不能沿用游船照片的坐标。

</details>

### 进阶用法

<details>
<summary><strong>增量运行与故障排查</strong></summary>

| 目标 | 命令 | 前提 |
| --- | --- | --- |
| 指定权重和新的输出目录 | `python reproduce.py --weights D:/models --out run02` | 权重目录可写，或已备齐四份文件 |
| 追加扩展实验 | `python reproduce.py --extension-only --out repeat` | 已完成基线生成、翻转、干预、评估与绘图 |
| 重算可由图像恢复的指标和图表 | `python reproduce.py --metrics-only --out repeat` | 保留完整无损输出及 ResNet-18 权重 |
| 只重测屋顶亮度 | `python src/roof.py --out repeat` | 两张预处理原片及各自的 `line0`、`contour` PNG 均存在 |
| 复核完整本地归档 | `python verify.py results` | 仅适用于拥有全部 174 个结果文件的目录 |

- **图片缺失**　请完整解压，避免直接在压缩包中打开 HTML。若只有精简包，先运行完整流程生成 `repeat/`，再执行增量任务或哈希检查。
- **权重校验失败**　检查报错中的文件路径和 `assets` 中相应的 SHA-256。重新下载受影响的文件，保留其他已核验的缓存。
- **复跑出现哈希差异**　先查看差异清单。`environment.json` 记录机器和软件版本，字体会影响绘图文件，计算设备也可能引入数值差异。结合 CSV 检查和原始测量值定位变化。
- **只有旧图、没有中间张量**　`--metrics-only` 与 `--extension-only` 互斥。前者无法从 8 位图像恢复量化前的归一化对照或反向梯度，缺失这些记录时用后者重跑扩展流程。

</details>

## 代码与数据

```text
实验工程/
├── 江上对照.html       离线双图对比与图表浏览
├── inputs/            4 张实景照片与 6 幅参考画
├── src/               生成器、优化器、干预方法和测量脚本
├── results/           随项目提供的基准结果
├── records/           运行日志与两次运行的文件校验清单
├── requirements.txt   锁定的 Python 依赖
├── reproduce.py       下载并校验权重，调度生成与评估
├── check_report.py    复算 CSV 中的指标关系
└── verify.py          比对完整输出的文件摘要
```

**文件命名**　例如 `city_ukiyoe_nst.png` 表示游船照片、浮世绘方向、标准 NST。主场景为 `city` 和 `alt`，跨场景数据为 `dusk` 和 `bridge`。`results/trace.csv` 记录全图优化，`results/regions/trace.csv` 记录区域优化，两者使用不同的损失定义。

| 模块 | 实现入口 | 主要产物 |
| --- | --- | --- |
| 图像生成与参数对照 | [models.py](src/models.py) · [run.py](src/run.py) | [优化轨迹](results/trace.csv) · [计时](results/timings.csv) |
| 输入翻转、平滑、残差回加 | [flip.py](src/flip.py) · [probe.py](src/probe.py) · [restore.py](src/restore.py) | [全图与局部指标](results/metrics.csv) · [近端与远端](results/sky_regions.csv) |
| 特征评估与敏感性分析 | [metrics.py](src/metrics.py) · [scale.py](src/scale.py) · [reference.py](src/reference.py) | [尺度](results/scale.csv) · [参考画](results/reference.csv) |
| 网络结构与梯度核对 | [anatomy.py](src/anatomy.py) · [gradient_check.py](src/gradient_check.py) | [逐层形状](results/anatomy/generator.csv) · [空间置换](results/anatomy/permutation.csv) · [梯度](results/gradients/gradients.csv) |
| 实例归一化 | [norm_control.py](src/norm_control.py) · [anatomy.py](src/anatomy.py) | [统计量复用](results/norm_control.csv) · [分段组合](results/anatomy/groups.csv) |
| 跨场景与局部回贴 | [transfer.py](src/transfer.py) · [blend.py](src/blend.py) | [跨场景](results/transfer.csv) · [回贴误差](results/blend/blend.csv) |
| 分区风格迁移 | [regions.py](src/regions.py) · [contours.py](src/contours.py) | [矩形分区](results/regions/evaluation.csv) · [轮廓分区](results/regions/contours.csv) |
| 边界与亮边 | [boundary.py](src/boundary.py) · [roof.py](src/roof.py) | [旧接缝](results/regions/boundary.csv) · [屋顶亮度](results/regions/roof.csv) |
| 可视化 | [figures.py](src/figures.py) · [diagnostics.py](src/diagnostics.py) · [comparison.py](src/comparison.py) | 完整运行后的 `repeat/figures/` 和 `repeat/anatomy/` |

<details>
<summary><strong>指标字典与取样坐标</strong></summary>

| 量 | CSV 字段 | 计算方式 |
| --- | --- | --- |
| 全图内容 C | `content_cos` | 冻结的 ResNet-18 第三组残差层输出展平，计算与原片的余弦相似度 |
| 主体细节 E | `detail_cos` | 全图亮度经 σ = 1 像素的高斯平滑后求梯度，截取主体框，计算两个梯度场的余弦相似度 |
| 风格距离 D | `dist_monet` 或 `dist_ukiyoe` | 对 ResNet-18 前两组残差层的 Gram 矩阵分别求与参考画的余弦距离，再取平均 |
| 天空暗点率 | `sky_dark_20_pct` | 亮度 Y 取 0.299R + 0.587G + 0.114B。在 0–255 灰度范围内，统计高斯平滑值（σ = 4）减 Y 大于 20 的像素百分比，另测阈值 12 和 30 |
| 高频残差 | `sky_highpass_rms` | 天空框内亮度与上述平滑值之差的均方根 |
| 云层梯度强度比 | `cloud_grad_ratio_sigma3` | 在 σ = 3 时以生成图的云框梯度范数除以原片的梯度范数 |

坐标取预处理后图像的像素位置，顺序为 `(左, 上, 右, 下)`，不含右边界和下边界。第二测量框在前两行取远端天空，后两行取云层。

| 场景 | 尺寸 | 天空框 | 第二测量框 | 主体框 |
| --- | --- | --- | --- | --- |
| `city` 游船 | 640 × 480 | 38,32,350,93 | 500,18,620,88 | 80,300,490,428 |
| `alt` 东方明珠 | 640 × 480 | 180,32,580,160 | 5,14,40,168 | 72,48,154,380 |
| `dusk` 暮色浦东 | 640 × 356 | 185,82,280,140 | 285,102,365,183 | 125,6,203,280 |
| `bridge` 金门大桥 | 640 × 480 | 22,36,184,154 | 455,28,621,176 | 238,14,429,274 |

暮色浦东的天空框与主体框重叠 18 列。[counts.csv](results/anatomy/counts.csv) 同时保留原框与排除重叠区的计数。阈值取 12 时，平滑后原框少 17 个暗点，去掉重叠区后反而多 7 个。

</details>

<details>
<summary><strong>模型配置、消融与浮点记录</strong></summary>

- **CycleGAN**　每种画风加载一个含 9 个残差块的生成器。`lr`、`ud`、`rot` 对应水平翻转、垂直翻转和旋转 180°，生成后恢复方向。`flat` 和 `blur` 分别替换局部均值、平滑局部输入，`r25`、`r50`、`r75` 按比例加回高频残差。`global`、`select` 和 `fused` 分别采用全图平滑、选择性平滑和四向融合。
- **归一化**　`groups.csv` 中编码、残差和解码段分别含 3、18、2 层。开关为 1 时按当前输入重算统计量，为 0 时复用原片统计量。`norm_control.csv` 的 MAE 取量化前张量，按 0–255 记录。对保存后的 8 位 PNG 求差可能出现舍入差异。
- **NST**　冻结 VGG19，以 `relu4_2` 计内容误差，以 `relu1_1` 至 `relu5_1` 的五个 Gram 矩阵计风格误差。Adam 从原片开始更新像素，学习率为 0.025，每步限制在 [0, 1]。全图损失为 `content + w × style + 0.2 × tv + g × gradient`。`weak`、`nst`、`strong` 的 w 依次为 1、5、25，g 均为 0。`edge` 取 w = 5、g = 2。
- **梯度校验**　16 次全图优化各保留 16 个记录点。四组标准 NST 另存第 10、30、90 步图像，并在 64 个记录点复核分项梯度之和。第 0 步内容梯度为零，方向余弦留空。梯度方向与 Adam 的实际更新方向可能不同。
- **局部回贴**　以直接生成图为底，在天空框内混入选择性平滑的结果。主体框和远端框或云框向外各保护 5 像素。`hard` 直接贴回，`soft4`、`soft8`、`soft16` 分别向内过渡 4、8、16 像素。`outside_rgb_max` 检查允许区外的像素变化，`peak_mix_luma` 只衡量混合权重跳变引入的亮度变化。

</details>

<details>
<summary><strong>分区约束、接缝与屋顶亮边</strong></summary>

`half` 将全局风格权重从 5 减至 2.5。`paired` 在此基础上为天空和江面分别增加权重为 1.25 的区域风格项，取 VGG19 前三组风格层的区域 Gram 误差均值。`swapped` 只对调参考区域。`contour` 使用 [LINES](src/contours.py) 中的天际线与水面线构造软掩膜。轮廓版还改变了覆盖范围，不能将全部变化都归因于边缘柔化。

| 图像 | 天空约束区 | 水面或浪纹约束区 |
| --- | --- | --- |
| 游船 | 18,12,370,113 | 496,360,640,480 |
| 东方明珠 | 160,12,600,180 | 10,400,460,480 |
| 预处理后的《神奈川冲浪里》 | 312,20,464,148 | 10,136,150,224 |

- **分区与采样**　`paired` 按特征格中心裁框。边界对照的 `box0`、`box4`、`line0` 和 `contour` 统一按面积缩放掩膜，分别对应矩形硬边、矩形柔化、轮廓硬边和轮廓柔化。柔化时 σ = 4 像素。`box0` 与 `paired` 的采样方式不同。
- **旧接缝**　游船取 x = 370、行 [32, 93)，东方明珠取 x = 600、行 [32, 160)。左右各取 16 列，用两侧暗点率的绝对差 `abs_gap_pp` 衡量原边界处的纹理突变，单位为百分点。
- **屋顶亮边**　两次取景均选 AURORA 招牌上方的屋顶。游船取横向 [440, 470)、楼顶行 94，塔景取 [525, 548)、楼顶行 255。在楼顶上方截取相邻两条等高带，靠近屋顶的均值减远端均值，再扣除原片的同一差值。带高为 20 像素时，轮廓柔化版的校正值分别为 −5.23 和 +7.80。两段屋顶为看图后选取，完整记录还包含 5、10、30 像素三档。

</details>

## 来源与署名

**项目作者**　周飞扬

照片、画作和预训练权重来自下列公开来源，使用或再分发相关材料时请分别查阅原始页面的许可说明。

| 类别 | 来源 |
| --- | --- |
| 主场景 | Brian Kell [江上游船](https://commons.wikimedia.org/wiki/File:Pudong,_Shanghai,_with_boat.jpg) · Ishai Bar [浦东天际线](https://commons.wikimedia.org/wiki/File:Shanghai-Pudong-Skyline.jpg) |
| 扩展场景 | Dynastie des Tang [暮色浦东](https://commons.wikimedia.org/wiki/File:Shanghai_Pudong_Skyline.jpg) · Jon Sullivan [金门大桥](https://commons.wikimedia.org/wiki/File:Golden_gate_bridge_in_San_Francisco.jpg) |
| 风格目标 | 克洛德·莫奈 [《日出·印象》](https://commons.wikimedia.org/wiki/File:Claude_Monet,_Impression,_soleil_levant,_1872.jpg) · 葛饰北斋 [《神奈川冲浪里》](https://www.metmuseum.org/art/collection/search/56353) |
| 仅用于评价的画作 | 莫奈 [《蛙塘》](https://commons.wikimedia.org/wiki/File:Monet_-_La_Grenouill%C3%A8re.jpg)、[《睡莲与日本桥》](https://commons.wikimedia.org/wiki/File:Water-Lilies-and-Japanese-Bridge-%281897-1899%29-Monet.jpg) · 北斋 [《骏州江尻》](https://www.metmuseum.org/art/collection/search/55735)、[《田子浦》](https://www.metmuseum.org/art/collection/search/56373) |

“仅用于评价”指这些画作未参与本项目的像素优化。无法确认预训练生成器是否在训练期间接触过它们。

- **生成与迁移**　[CycleGAN 项目与论文](https://junyanz.github.io/CycleGAN/) · [训练实现](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/cycle_gan_model.py) · [预训练权重](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/scripts/download_cyclegan_model.sh) · [Gatys 等的神经风格迁移](https://arxiv.org/abs/1508.06576)
- **特征与归一化**　[VGG](https://arxiv.org/abs/1409.1556) · [ResNet](https://arxiv.org/abs/1512.03385) · [Instance Normalization](https://arxiv.org/abs/1607.08022)
- **框架实现**　[PyTorch InstanceNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.InstanceNorm2d.html) · [eval 与自动求导](https://docs.pytorch.org/docs/2.7/notes/autograd.html#evaluation-mode-nn-module-eval)
