# image_consistency_tool

`image_consistency_tool` 是一个只通过 Python `import` 使用的增量照片查重
库。当前版本使用 Meta SSCD（Self-Supervised Descriptor for Image Copy
Detection）作为历史队列的候选检索与默认判定算法。

项目不提供命令行入口。

## 主要能力

- 使用官方推荐的 `sscd_disc_mixup` TorchScript 模型；
- 每张图片生成 512 维 L2 归一化 SSCD 描述符；
- 通过 NumPy 向量化余弦相似度扫描历史队列；
- 规范化像素 SHA-256 完全一致时跳过 SSCD 推理；
- 支持 JPEG/WebP 重压缩、缩放、裁剪、水印、标记和局部遮挡等复制变化；
- 可选使用 SSIM、CIEDE2000、像素误差和低频结构做二次确认；
- 支持 PNG、JPEG、BMP、WebP、TIFF、GIF 等 Pillow 可解码格式；
- 修正 EXIF Orientation、处理 ICC 色彩配置和透明背景；
- 支持 CPU、CUDA、批量生成描述符和模型本地缓存；
- 保留单次图片比较、持续比较会话和业务概率模型 API。

## 1. 安装

要求：

- Python `3.12.10`
- NumPy
- Pillow
- scikit-image
- SSCD 推理需要 PyTorch

安装核心比较库：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

安装 SSCD 推理依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[sscd]"
```

需要训练概率模型时：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

开发环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

如果需要指定 CUDA 版本，请先按照 PyTorch 官方安装方式安装相应的
`torch`，然后安装本项目核心包。

## 2. 最常用场景：新照片检查后入队

工作流程：

1. 新来一张照片；
2. 先检查规范化像素 SHA-256；
3. 未完全一致时计算一次 SSCD 描述符；
4. 与历史描述符做向量化余弦相似度搜索；
5. 命中时返回最相似的已有照片；
6. 未命中时把新照片和描述符加入队列。

```python
from image_consistency import PhotoQueueIndex


with PhotoQueueIndex() as queue:
    incoming_paths = [
        "incoming/photo-001.jpg",
        "incoming/photo-002.jpg",
        "incoming/photo-003.webp",
    ]

    for photo_path in incoming_paths:
        result = queue.check_and_add(photo_path)

        if result.matched:
            print(
                "发现复制或相似照片：",
                result.matched_entry.source_path,
            )
            print(
                "SSCD 余弦相似度：",
                result.sscd_similarity,
            )
        else:
            print(
                "未发现重复，已加入队列：",
                result.entry.source_path,
            )
```

必须在程序运行期间复用同一个 `PhotoQueueIndex` 实例。每次重新创建都会
得到一个空索引。

## 3. SSCD 模型

默认模型：

```text
sscd_disc_mixup.torchscript.pt
```

模型信息：

- 主干：ResNet-50
- 描述符：512 维
- 描述符已做 L2 归一化
- 默认输入：直接缩放到 `320×320`
- 颜色归一化：ImageNet mean/std
- 默认相似度阈值：`0.75`
- 模型 SHA-256：
  `9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`

官方项目：

```text
https://github.com/facebookresearch/sscd-copy-detection
```

官方模型：

```text
https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt
```

第一次需要 SSCD 推理时，默认模型会被下载并校验 SHA-256。Windows 默认
缓存位置：

```text
%LOCALAPPDATA%\image_consistency\models\
```

可以通过环境变量覆盖缓存根目录：

```powershell
$env:IMAGE_CONSISTENCY_CACHE_DIR = "D:\model-cache"
```

## 4. 自定义 `SSCDEncoder`

```python
from image_consistency import PhotoQueueIndex, SSCDEncoder


encoder = SSCDEncoder(
    model_path="models/sscd_disc_mixup.torchscript.pt",
    device="cuda",
    input_size=320,
    batch_size=32,
    auto_download=False,
)

with encoder:
    with PhotoQueueIndex(
        sscd_encoder=encoder,
        sscd_similarity_threshold=0.75,
    ) as queue:
        result = queue.check_and_add(
            "incoming/photo.jpg",
        )
```

### 4.1 `SSCDEncoder` 参数

```python
SSCDEncoder(
    *,
    model_path=None,
    cache_dir=None,
    model_url=DEFAULT_MODEL_URL,
    model_sha256=None,
    device=None,
    input_size=320,
    batch_size=16,
    auto_download=True,
)
```

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `model_path` | `None` | 本地 TorchScript 模型；传入时不会自动下载 |
| `cache_dir` | 系统缓存目录 | 默认模型的缓存目录 |
| `model_url` | 官方模型地址 | 自动下载来源 |
| `model_sha256` | 官方哈希 | 自定义模型可传入自己的 SHA-256 |
| `device` | 自动选择 | CUDA 可用时用 `cuda`，否则用 `cpu` |
| `input_size` | `320` | 模型输入正方形边长 |
| `batch_size` | `16` | `encode_many()` 默认批大小 |
| `auto_download` | `True` | 默认模型缺失时是否自动下载 |

常用方法：

```python
descriptor = encoder.encode(pil_image)
descriptors = encoder.encode_many(
    pil_images,
    batch_size=32,
)
print(encoder.model_info())
encoder.close()
```

`encode()` 返回形状为 `(512,)` 的 `numpy.float32` 数组；
`encode_many()` 返回 `(N, 512)` 数组。返回值都会再次做 L2 归一化。

## 5. 初始化已有照片队列

启动时从数据库或目录加载已有图片：

```python
from image_consistency import PhotoQueueIndex, SSCDEncoder


existing_paths = [
    "photos/001.jpg",
    "photos/002.jpg",
    "photos/003.png",
]

with SSCDEncoder(
    device="cuda",
    batch_size=64,
) as encoder:
    with PhotoQueueIndex(
        sscd_encoder=encoder,
    ) as queue:
        queue.add_many(
            existing_paths,
            batch_size=64,
        )

        result = queue.check_and_add(
            "incoming/new-photo.jpg",
        )
```

`add_many()` 会批量执行模型推理，GPU 场景下比逐张 `add()` 更合适。

`PhotoQueueIndex` 当前是内存索引。建议把路径、业务 ID、规范化哈希和
SSCD 描述符写入业务数据库。进程重启后可以跳过模型推理，直接恢复：

```python
import numpy as np


descriptor = np.asarray(
    database_record["sscd_descriptor"],
    dtype=np.float32,
)

queue.add_precomputed(
    database_record["source_path"],
    descriptor,
    item_id=database_record["photo_id"],
)
```

保存新入队照片的描述符：

```python
result = queue.check_and_add(
    "incoming/photo.jpg",
    item_id="photo-1001",
)

if result.added:
    descriptor = queue.descriptor_for(
        result.entry.item_id,
    )
    save_to_database(
        photo_id=result.entry.item_id,
        source_path=result.entry.source_path,
        descriptor=descriptor.tolist(),
    )
```

## 6. `PhotoQueueIndex` 参数

```python
PhotoQueueIndex(
    *,
    canonicalization=None,
    feature_config=None,
    threshold_profile="photographic",
    sscd_encoder=None,
    sscd_similarity_threshold=0.75,
    verify_with_metrics=False,
    max_candidates=32,
    session=None,
    initial_capacity=64,
)
```

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `canonicalization` | `None` | 图片解码、方向、ICC 和透明背景配置 |
| `feature_config` | 自动配置 | 默认允许不同分辨率图片做二次确认 |
| `threshold_profile` | `"photographic"` | `verify_with_metrics=True` 时使用的指标配置 |
| `sscd_encoder` | 自动创建 | 可传入复用的 `SSCDEncoder` 或兼容编码器 |
| `sscd_similarity_threshold` | `0.75` | SSCD 余弦相似度下限，范围 `-1..1` |
| `verify_with_metrics` | `False` | 是否要求 SSCD 和传统指标同时通过 |
| `max_candidates` | `32` | 最多保留多少个高相似候选 |
| `session` | `None` | 可复用外部 `ComparisonSession` |
| `initial_capacity` | `64` | 描述符矩阵初始容量，不足时自动扩容 |

### 6.1 阈值语义

SSCD 描述符已归一化，因此历史扫描使用：

```python
similarity = history_descriptors @ incoming_descriptor
```

相似度越接近 `1.0`，图片越可能是同一来源的复制版本。

官方文档给出的 `0.75` 是 DISC 数据集上的参考值，不代表所有业务数据都
适用。生产使用时应使用自己的正负样本校准：

- 阈值降低：裁剪、水印、遮挡等变化的召回率更高，误报可能增加；
- 阈值提高：误报更少，但可能漏掉变化较大的复制图片。

### 6.2 是否启用传统指标确认

默认：

```python
PhotoQueueIndex(
    verify_with_metrics=False,
)
```

SSCD 达到阈值就判为匹配，适合：

- 裁剪；
- 水印；
- 红框、红勾或文字标记；
- 局部遮挡；
- 大幅重压缩；
- 同一底图的二次加工。

如果必须降低误报，可启用：

```python
PhotoQueueIndex(
    verify_with_metrics=True,
    threshold_profile="balanced",
)
```

此时必须满足：

```text
SSCD 相似度达到阈值
并且
SSIM / DeltaE / 像素 / 低频结构规则通过
```

传统指标对裁剪和明显覆盖更严格，因此启用后可能降低 SSCD 对复杂复制变化
的召回能力。

## 7. 队列方法

### 检查，无匹配时入队

```python
result = queue.check_and_add(
    "incoming/photo.jpg",
    item_id="photo-record-1001",
)
```

### 只查询，不修改队列

```python
result = queue.search("incoming/photo.jpg")
```

### 不查重，直接加入

```python
entry = queue.add(
    "photos/existing.jpg",
    item_id="photo-record-0001",
)
```

### 批量加入

```python
entries = queue.add_many(
    existing_paths,
    batch_size=32,
)
```

`add_many()` 按批次读取和推理，不会先把全部历史图片同时解码到内存。

### 使用已保存的描述符恢复

```python
entry = queue.add_precomputed(
    "photos/existing.jpg",
    saved_descriptor,
    item_id="photo-record-0001",
)
```

### 获取某条记录的描述符

```python
descriptor = queue.descriptor_for(
    "photo-record-0001",
)
```

返回的是描述符副本，修改它不会影响索引。

### 其他

```python
print(len(queue))
print(queue.entries)
queue.close()
```

## 8. `QueueCheckResult`

| 字段 | 类型 | 说明 |
|---|---|---|
| `matched` | `bool` | 是否找到复制或相似图片 |
| `added` | `bool` | 本次是否已将新图片加入队列 |
| `incoming_path` | `str` | 新图片绝对路径 |
| `entry` | `QueueEntry \| None` | 新增后的队列记录 |
| `matched_entry` | `QueueEntry \| None` | 命中的已有记录 |
| `comparison` | `ComparisonResult \| None` | 传统指标确认结果 |
| `exact_hash_match` | `bool` | 是否通过规范化像素 SHA-256 直接命中 |
| `sscd_candidates` | `int` | 达到 SSCD 阈值的候选数量 |
| `sscd_similarity` | `float \| None` | 命中或最高候选的余弦相似度 |
| `confirmed_comparisons` | `int` | 实际执行的传统完整比较次数 |
| `queue_size` | `int` | 操作结束后的队列大小 |

```python
payload = result.to_dict()
```

## 9. 使用业务 ID

```python
with PhotoQueueIndex() as queue:
    queue.add(
        "photos/original.jpg",
        item_id="database-photo-1001",
    )

    result = queue.check_and_add(
        "incoming/candidate.jpg",
        item_id="database-photo-1002",
    )

    if result.matched:
        print(result.matched_entry.item_id)
```

`item_id` 在同一个队列中必须唯一。未传入时使用图片绝对路径。

## 10. 持续传统比较会话

不需要 SSCD 队列、但会持续比较相同参考图时，可以单独使用
`ComparisonSession`：

```python
from image_consistency import ComparisonSession


with ComparisonSession(
    threshold_profile="photographic",
    cache_max_bytes=256 * 1024 * 1024,
    cache_max_entries=32,
    metric_workers=3,
) as session:
    reference = session.prepare("photos/reference.jpg")

    for candidate_path in candidate_paths:
        candidate = session.prepare(candidate_path)
        result = session.compare_prepared(
            reference,
            candidate,
        )
        print(
            candidate_path,
            result.decision.equivalent,
        )
```

## 11. 单次传统比较

```python
from image_consistency import compare_images


result = compare_images(
    "photos/source.png",
    "photos/candidate.jpg",
    threshold_profile="photographic",
    diff_output="local-output/diff.png",
)

print(result.decision.equivalent)
print(result.features["ssim_gray"])
print(result.features["mae"])
```

可选判定配置：

| 配置 | 用途 |
|---|---|
| `exact` | 规范化像素必须完全一致 |
| `strict` | UI、文档、文字和局部改动敏感 |
| `balanced` | 常规跨格式重编码 |
| `photographic` | JPEG/WebP 有损压缩和不同分辨率照片 |

## 12. 图片规范化参数

```python
from image_consistency import CanonicalizationConfig


config = CanonicalizationConfig(
    background_rgb=(255, 255, 255),
    max_pixels=40_000_000,
    frame_policy="reject",
    frame_index=0,
    invalid_icc_policy="fallback",
)
```

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `background_rgb` | `(255,255,255)` | 透明图片合成背景 |
| `max_pixels` | `40_000_000` | 单张图片最大像素数 |
| `frame_policy` | `"reject"` | `reject`、`first` 或 `index` |
| `frame_index` | `0` | 选择的 0 基帧号 |
| `invalid_icc_policy` | `"fallback"` | 无效 ICC 使用回退或拒绝 |

## 13. 传统特征参数

```python
from image_consistency import FeatureConfig


config = FeatureConfig(
    size_policy="resize-second-to-first",
    analysis_max_dimension=512,
    perceptual_delta_e_threshold=2.3,
    pixel_tolerances=(1, 2, 4, 8, 12),
)
```

这些参数只影响：

- `compare_images()`；
- `ComparisonSession`；
- `PhotoQueueIndex(verify_with_metrics=True)`。

它们不影响 SSCD 描述符生成和余弦相似度。

## 14. 算法流程

```text
新照片
  │
  ├─ EXIF / ICC / Alpha / RGB 规范化
  │
  ├─ 规范化像素 SHA-256
  │    └─ 完全一致：直接返回匹配
  │
  ├─ 直接缩放为 320×320
  ├─ ImageNet mean/std 归一化
  ├─ SSCD ResNet-50 TorchScript 推理
  ├─ 获得 512 维 L2 归一化描述符
  ├─ 与历史描述符矩阵做余弦相似度扫描
  │
  ├─ similarity >= threshold
  │    ├─ 默认：返回最高相似记录
  │    └─ 可选：再执行传统指标确认
  │
  └─ 无匹配：描述符与照片元数据加入队列
```

## 15. 性能和存储

每张 SSCD 描述符使用 512 个 `float32`：

```text
512 × 4 bytes = 2048 bytes
```

不含 Python 和索引元数据时：

- 10,000 张约 19.5 MiB；
- 100,000 张约 195 MiB；
- 1,000,000 张约 1.91 GiB。

CPU 单张推理明显慢于传统轻量哈希；SSCD 的收益主要是更强的裁剪、
覆盖和二次加工召回能力。大量历史照片初始化时建议：

- 使用 `add_many()`；
- GPU 上增大 `batch_size`；
- 长期保存已经计算好的描述符；
- 百万级索引可在业务层接入 FAISS 等向量索引。

## 16. 公共导入 API

```python
from image_consistency import (
    CanonicalizationConfig,
    ComparisonResult,
    ComparisonSession,
    DescriptorEncoder,
    FeatureConfig,
    PhotoQueueIndex,
    ProbabilityModel,
    QueueCheckResult,
    QueueEntry,
    SSCDEncoder,
    compare_images,
    load_probability_model,
    train_probability_model,
)
```

## 17. 许可证与模型来源

SSCD 原项目使用 MIT License。本项目不会把约 98 MB 的 TorchScript 模型
提交到 Git 仓库；默认在第一次推理时从官方地址下载，并使用固定
SHA-256 校验。
