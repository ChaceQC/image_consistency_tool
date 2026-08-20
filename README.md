# image_consistency_tool

`image_consistency_tool` 是一个只通过 Python `import` 使用的图片一致性与
增量照片查重库。项目不提供命令行入口。

主要能力：

- 新照片与持续增长的历史照片队列查重；
- 规范化像素 SHA-256 精确查重；
- 256 位 pHash 与 256 位 dHash 组合指纹候选召回；
- NumPy 向量化 Hamming 距离扫描；
- 对候选执行 SSIM、CIEDE2000、边缘、像素误差和低频结构确认；
- 支持 PNG、JPEG、BMP、WebP、TIFF、GIF 等 Pillow 可解码格式；
- 修正 EXIF Orientation、处理 ICC 色彩配置和透明背景；
- 支持持续会话中的解码缓存和线程池复用；
- 可使用业务标注数据训练概率模型。

## SSCD 分支

`main` 保留轻量的 pHash+dHash 候选召回方案，适合 CPU 部署、普通压缩/
缩放查重以及对内存占用敏感的场景。

项目同时提供基于 Meta SSCD（Self-Supervised Descriptor for Image Copy
Detection）的独立实现：

- [`sscd` 分支](https://github.com/ChaceQC/image_consistency_tool/tree/sscd)：
  稳定的 SSCD 功能分支；
- [`dev` 分支](https://github.com/ChaceQC/image_consistency_tool/tree/dev)：
  当前已变基到 `sscd`，用于后续开发验证。

SSCD 分支使用官方推荐的 `sscd_disc_mixup` TorchScript 模型：

- ResNet-50 主干；
- 每张图片生成 512 维 L2 归一化描述符；
- 输入直接缩放为 `320×320` 并使用 ImageNet mean/std 归一化；
- 使用余弦相似度扫描历史描述符；
- 默认参考阈值为 `0.75`；
- 保留规范化像素 SHA-256 完全一致快速路径；
- 支持批量推理和从数据库恢复预计算描述符；
- 可选叠加本项目现有的 SSIM、DeltaE、像素和低频结构确认。

官方 SSCD 项目：

[facebookresearch/sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection)

### 安装 SSCD 分支

克隆指定分支：

```powershell
git clone --branch sscd `
  https://github.com/ChaceQC/image_consistency_tool.git
cd image_consistency_tool
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[sscd]"
```

也可以从 GitHub 分支直接安装：

```powershell
py -3.12 -m pip install `
  "image-consistency[sscd] @ git+https://github.com/ChaceQC/image_consistency_tool.git@sscd"
```

如果需要特定 CUDA 版本，应先按照 PyTorch 官方说明安装对应的 `torch`，
再安装本项目。

### SSCD 使用示例

```python
from image_consistency import PhotoQueueIndex, SSCDEncoder


with SSCDEncoder(
    device="cpu",       # NVIDIA GPU 可使用 "cuda"
    batch_size=16,
) as encoder:
    with PhotoQueueIndex(
        sscd_encoder=encoder,
        sscd_similarity_threshold=0.75,
        verify_with_metrics=False,
    ) as queue:
        queue.add_many(
            existing_photo_paths,
            batch_size=16,
        )

        result = queue.check_and_add(
            "incoming/new-photo.jpg",
        )

        if result.matched:
            print(result.matched_entry.source_path)
            print(result.sscd_similarity)
        else:
            print("未命中，已加入队列")
```

第一次执行 SSCD 推理时会下载约 98.8 MB 的官方 TorchScript 模型，并使用
固定 SHA-256 校验。模型不会保存在本 Git 仓库中。

### main 与 SSCD 对比

| 项目 | `main`：pHash+dHash | `sscd`：SSCD |
|---|---|---|
| 核心依赖 | NumPy、Pillow、scikit-image | 额外需要 PyTorch 和约 98.8 MB 模型 |
| 历史特征大小 | 64 字节/张 | 2,048 字节/张（512×float32） |
| JPEG/WebP 重压缩 | 较好 | 更好 |
| 不同分辨率 | 较好 | 更好 |
| 裁剪 | 较弱 | 明显更强 |
| 水印、文字、红框和遮挡 | 一般 | 更强 |
| CPU 推理成本 | 很低 | 较高 |
| GPU 批处理 | 通常没有必要 | 推荐用于批量初始化 |
| 百万级索引 | 轻量 Hamming 扫描 | 建议接入 FAISS 等向量索引 |

在 AMD Ryzen 7 6800H、PyTorch CPU 环境的本地实测中：

- `main` 的实际增长队列单张中位耗时约 `110.9 ms`；
- SSCD 模型加载后的单张处理约 `105～301 ms`；
- 新进程首次加载模型并完成首次推理约 `2.88 s`；
- 原图与 JPEG Q50 版本的 SSCD 相似度为 `0.9882`；
- 两张不同真实照片的 SSCD 相似度约为 `0.0038`。

这些数字不包含首次模型网络下载，且会随图片大小、CPU/GPU、批大小和存储
速度变化。

选择建议：

- 只处理完全相同、重压缩和普通缩放：优先使用 `main`；
- 需要识别裁剪、水印、遮挡、标记和二次加工：优先使用 `sscd`；
- 需要降低 SSCD 误报：在 `sscd` 分支设置
  `verify_with_metrics=True`，再用 `balanced` 或 `strict` 规则确认。

## 1. 环境与安装

要求：

- Python `3.12.10`
- NumPy
- Pillow
- scikit-image

在项目根目录安装核心库：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

需要训练概率模型时安装可选依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

开发环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## 2. 推荐用法：增量照片队列查重

适用流程：

1. 新来一张照片；
2. 与现有照片队列检查是否重复或相似；
3. 命中时返回已有照片；
4. 未命中时自动加入队列；
5. 下一张照片继续与更新后的队列检查。

```python
from image_consistency import PhotoQueueIndex


with PhotoQueueIndex(
    threshold_profile="photographic",
) as queue:
    incoming_paths = [
        "incoming/photo-001.jpg",
        "incoming/photo-002.jpg",
        "incoming/photo-003.webp",
    ]

    for photo_path in incoming_paths:
        result = queue.check_and_add(photo_path)

        if result.matched:
            print(
                "发现相似照片：",
                result.matched_entry.source_path,
            )
        else:
            print(
                "未发现相似照片，已入队：",
                result.entry.source_path,
            )
```

必须在程序运行期间复用同一个 `PhotoQueueIndex` 实例。每次新建实例都会
得到一个空队列。

### 2.1 初始化已有照片

如果照片记录保存在数据库或目录中，程序启动后可先重建内存索引：

```python
from image_consistency import PhotoQueueIndex


existing_paths = [
    "photos/001.jpg",
    "photos/002.jpg",
    "photos/003.png",
]

queue = PhotoQueueIndex()
queue.add_many(existing_paths)

result = queue.check_and_add("incoming/new-photo.jpg")
print(result.to_dict())

queue.close()
```

`PhotoQueueIndex` 是内存索引，不会自动持久化数据库。进程重启后应从业务
数据库、文件清单或对象存储元数据重新调用 `add()` / `add_many()`。

### 2.2 使用业务 ID

```python
from image_consistency import PhotoQueueIndex


with PhotoQueueIndex() as queue:
    queue.add(
        "photos/original.jpg",
        item_id="photo-record-1001",
    )

    result = queue.check_and_add(
        "incoming/candidate.jpg",
        item_id="photo-record-1002",
    )

    if result.matched:
        print(result.matched_entry.item_id)
```

`item_id` 在单个队列中必须唯一。未传入时使用图片绝对路径。

### 2.3 只查询，不自动入队

```python
result = queue.search("incoming/candidate.jpg")

if result.matched:
    print("命中：", result.matched_entry.source_path)
else:
    print("未命中，队列没有变化")
```

### 2.4 `PhotoQueueIndex` 参数

```python
PhotoQueueIndex(
    *,
    canonicalization=None,
    feature_config=None,
    threshold_profile="photographic",
    perceptual_hash_distance=24,
    difference_hash_distance=32,
    session=None,
    initial_capacity=64,
)
```

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `canonicalization` | `None` | 图片解码、颜色、透明背景和动画处理配置 |
| `feature_config` | 自动配置 | 默认使用 `resize-second-to-first`，允许不同分辨率的同一照片进入完整确认 |
| `threshold_profile` | `"photographic"` | 候选图片的最终判定配置 |
| `perceptual_hash_distance` | `24` | 256 位 pHash 候选距离上限，范围 `0..256` |
| `difference_hash_distance` | `32` | 256 位 dHash 候选距离上限，范围 `0..256` |
| `session` | `None` | 复用外部 `ComparisonSession`；传入后不要再传前两项配置 |
| `initial_capacity` | `64` | 指纹数组初始容量，不足时自动扩容 |

pHash/dHash 阈值只负责候选召回，不直接决定最终是否相似：

- 阈值越小：候选更少、速度更快，但过小可能漏掉强压缩或明显缩放版本；
- 阈值越大：召回更宽松，但需要更多完整确认；
- 最终结果仍由 `threshold_profile` 或概率模型决定。

### 2.5 `PhotoQueueIndex` 方法

| 方法或属性 | 作用 |
|---|---|
| `check_and_add(path, item_id=None)` | 查询；无匹配时加入队列 |
| `search(path)` | 只查询，不修改队列 |
| `add(path, item_id=None)` | 不查重，直接加入 |
| `add_many(paths)` | 批量直接加入 |
| `entries` | 返回当前 `QueueEntry` 只读元组 |
| `len(queue)` | 当前队列数量 |
| `close()` | 关闭内部会话和工作线程 |

### 2.6 `QueueCheckResult` 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `matched` | `bool` | 是否找到重复或相似照片 |
| `added` | `bool` | 本次是否已将新照片加入队列 |
| `incoming_path` | `str` | 新照片绝对路径 |
| `entry` | `QueueEntry \| None` | 新增成功后的队列记录 |
| `matched_entry` | `QueueEntry \| None` | 命中的已有记录 |
| `comparison` | `ComparisonResult \| None` | 候选完整确认结果；哈希直接命中时为空 |
| `exact_hash_match` | `bool` | 是否通过规范化像素 SHA-256 直接命中 |
| `fingerprint_candidates` | `int` | 指纹扫描召回的候选数量 |
| `confirmed_comparisons` | `int` | 实际执行的完整比较次数 |
| `queue_size` | `int` | 操作结束后的队列大小 |

结果可以直接转换为字典：

```python
payload = result.to_dict()
```

## 3. 持续比较会话

当业务不是增长队列，但会持续比较相同参考图或重复访问相同文件时，使用
`ComparisonSession`。它会缓存规范化图片，并复用指标线程池。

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

    print(session.cache_info())
```

也可以直接传路径：

```python
result = session.compare(
    "photos/reference.jpg",
    "photos/candidate.webp",
)
```

### 3.1 `ComparisonSession` 参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `canonicalization` | `None` | `CanonicalizationConfig` |
| `feature_config` | `None` | `FeatureConfig` |
| `threshold_profile` | `"balanced"` | 默认阈值配置 |
| `probability_model` | `None` | 已加载的概率模型 |
| `probability_threshold` | `None` | 覆盖模型中的判定阈值 |
| `cache_max_bytes` | `256 MiB` | 解码后 RGB 图片缓存的估算字节上限；`0` 表示关闭 |
| `cache_max_entries` | `32` | 缓存文件数上限；`0` 表示关闭 |
| `metric_workers` | `3` | 独立指标组的线程数，必须大于 0 |

缓存键包含绝对路径和文件大小、修改时间、创建时间签名。文件被重新保存后，
旧缓存会自动失效。

常用方法：

```python
session.prepare(path)
session.compare(path_a, path_b)
session.compare_prepared(canonical_a, canonical_b)
session.cache_info()
session.clear_cache()
session.close()
```

## 4. 单次比较

```python
from image_consistency import compare_images


result = compare_images(
    "photos/source.png",
    "photos/candidate.jpg",
    threshold_profile="photographic",
    diff_output="local-output/diff.png",
    diff_pixel_tolerance=8,
)

print(result.decision.equivalent)
print(result.decision.path)
print(result.features["ssim_gray"])
print(result.features["mae"])
print(result.to_dict())
```

### 4.1 `compare_images` 参数

```python
compare_images(
    image_a,
    image_b,
    *,
    canonicalization=None,
    feature_config=None,
    threshold_profile="balanced",
    probability_model=None,
    probability_threshold=None,
    diff_output=None,
    diff_pixel_tolerance=8,
)
```

| 参数 | 说明 |
|---|---|
| `image_a` / `image_b` | 图片路径，支持 `str` 或 `pathlib.Path` |
| `canonicalization` | 规范化解码配置 |
| `feature_config` | 尺寸策略、分析分辨率和像素阈值配置 |
| `threshold_profile` | 无概率模型时使用的最终判定配置 |
| `probability_model` | 使用业务模型输出一致概率 |
| `probability_threshold` | 覆盖模型判定阈值，只能与模型一起使用 |
| `diff_output` | 可选差异图输出路径 |
| `diff_pixel_tolerance` | 差异图忽略的通道误差，范围 `0..255` |

使用概率模型时，模型已经固定 `canonicalization` 和 `feature_config`，调用
时不要再次传入这两项。

## 5. 判定配置

| 配置 | 建议用途 | 特点 |
|---|---|---|
| `exact` | PNG/BMP/无损 WebP 等无损跨格式查重 | 规范化像素必须完全一致 |
| `strict` | UI 截图、文档渲染、文字和局部改动敏感场景 | 最严格的感知比较 |
| `balanced` | 常规跨格式重编码 | 对轻度编码差异容忍，仍关注局部修改 |
| `photographic` | 照片、JPEG/WebP 压缩和不同分辨率版本 | 对有损压缩最宽容 |

`photographic` 判断的是“是否来自同一视觉内容”。如果增加红勾、水印或
少量文字也必须视为不同，优先使用 `balanced` 或 `strict`。

## 6. 规范化配置

```python
from image_consistency import CanonicalizationConfig


canonicalization = CanonicalizationConfig(
    background_rgb=(255, 255, 255),
    max_pixels=40_000_000,
    frame_policy="reject",
    frame_index=0,
    invalid_icc_policy="fallback",
)
```

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `background_rgb` | `(255, 255, 255)` | 透明图片合成背景 |
| `max_pixels` | `40_000_000` | 单张图片最大规范化像素数 |
| `frame_policy` | `"reject"` | 动画/多页图片策略：`reject`、`first`、`index` |
| `frame_index` | `0` | `frame_policy="index"` 时选择的 0 基帧号 |
| `invalid_icc_policy` | `"fallback"` | 无效 ICC 策略：`fallback` 或 `reject` |

## 7. 特征配置

```python
from image_consistency import FeatureConfig


feature_config = FeatureConfig(
    size_policy="resize-second-to-first",
    analysis_max_dimension=512,
    perceptual_delta_e_threshold=2.3,
    pixel_tolerances=(1, 2, 4, 8, 12),
)
```

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `size_policy` | `"strict"` | `strict` 或 `resize-second-to-first` |
| `analysis_max_dimension` | `512` | SSIM、DeltaE、边缘和变化区域分析图最长边 |
| `perceptual_delta_e_threshold` | `2.3` | 变化区域的 CIEDE2000 阈值 |
| `pixel_tolerances` | `(1,2,4,8,12)` | 全分辨率像素差比例统计阈值 |

`PhotoQueueIndex` 未显式传入 `FeatureConfig` 时，会覆盖单次比较的默认尺寸
策略，自动使用 `resize-second-to-first`。

## 8. 概率模型

概率训练需要安装：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

训练清单使用 UTF-8 CSV：

```csv
image_a,image_b,label,split,group_id
images/a.png,images/a-q75.jpg,1,train,photo-a
images/b.png,images/c.png,0,train,pair-b-c
```

字段：

- 必填：`image_a,image_b,label`
- 可选：`split,group_id`
- `label` 接受 `1/0`、`same/different`、`一致/不一致`
- `split` 接受 `train/calibration/test`
- 图片路径相对于 CSV 文件所在目录
- 至少 30 对图片，每类至少 10 对；实际业务建议每类数百对以上

训练：

```python
from image_consistency import (
    FeatureConfig,
    train_probability_model,
)


model, report = train_probability_model(
    "training/pairs.csv",
    "models/photo-similarity-v1.json",
    report_output="models/photo-similarity-v1-report.json",
    feature_config=FeatureConfig(
        size_policy="resize-second-to-first",
    ),
    calibration_method="sigmoid",
    target_false_positive_rate=0.01,
    seed=42,
)

print(report["decision_threshold"])
print(report["test_metrics"])
```

加载并比较：

```python
from image_consistency import (
    ComparisonSession,
    load_probability_model,
)


model = load_probability_model(
    "models/photo-similarity-v1.json"
)

with ComparisonSession(
    probability_model=model,
) as session:
    result = session.compare(
        "photos/source.jpg",
        "photos/candidate.webp",
    )

    print(result.decision.probability)
    print(result.decision.equivalent)
```

用于增量队列：

```python
from image_consistency import (
    ComparisonSession,
    PhotoQueueIndex,
    load_probability_model,
)


model = load_probability_model("models/photo-similarity-v1.json")

with ComparisonSession(probability_model=model) as session:
    with PhotoQueueIndex(session=session) as queue:
        result = queue.check_and_add("incoming/photo.jpg")
```

概率模型使用可检查的 JSON，不加载 pickle/joblib。

## 9. 算法流程

增量队列使用两阶段算法：

```text
新照片
  ├─ EXIF / ICC / Alpha / RGB 规范化
  ├─ 规范化像素 SHA-256 精确查重
  ├─ 256 位 pHash + 256 位 dHash
  ├─ 向量化 Hamming 距离扫描历史指纹
  └─ 仅对候选执行完整指标确认
       ├─ 全分辨率像素 MAE / RMSE / 分位数
       ├─ 灰度与彩色 SSIM
       ├─ CIEDE2000 DeltaE
       ├─ Sobel 边缘差异
       ├─ 连通变化区域
       └─ 低频 SSIM / NCC / 分块误差
```

历史照片通常只保存路径、规范化哈希、尺寸和 512 位组合指纹。只有召回
候选时才重新取得已有图片并执行完整确认。

## 10. 性能参考

在 AMD Ryzen 7 6800H、Python 3.12.10 上，用 30 张实际照片按到达顺序
增长队列：

- 单张中位耗时约 `110.9 ms`
- P95 约 `161.9 ms`
- 29 张无匹配入队，1 张命中相似图
- 全量逐对需要 433 次完整比较
- 指纹索引实际执行 1 次完整比较

性能取决于：

- 新图尺寸和编码格式；
- 磁盘或对象存储读取速度；
- 历史指纹数量；
- 候选召回数量；
- 判定配置；
- CPU、内存和并发负载。

## 11. 注意事项

- 索引记录引用原图片路径；候选确认时原文件应仍然可读取。
- `PhotoQueueIndex` 当前是单进程内存索引，跨进程共享应由业务层负责。
- SVG、PDF、相机 RAW 应先按固定画布和颜色流程光栅化。
- 默认比较 8 位 sRGB 视觉内容，不适合科学成像原始 16/32 位数值一致性。
- 涉及身份核验、财务、医疗或取证时，应使用真实业务数据校准概率模型。
- 多线程同时修改同一个 `PhotoQueueIndex` 前，应在业务层串行化入队操作。

## 12. 公共导入 API

```python
from image_consistency import (
    CanonicalizationConfig,
    ComparisonResult,
    ComparisonSession,
    FeatureConfig,
    PhotoQueueIndex,
    ProbabilityModel,
    QueueCheckResult,
    QueueEntry,
    compare_images,
    load_probability_model,
    train_probability_model,
)
```
