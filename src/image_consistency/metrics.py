from __future__ import annotations

import math
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from skimage import color, filters, measure
from skimage.metrics import structural_similarity

from .errors import SizeMismatchError
from .types import CanonicalImage, FeatureConfig


FEATURE_SCHEMA = "image-consistency-features-v2"
PIXEL_STRIP_HEIGHT = 256
COMPRESSION_ANALYSIS_MAX_DIMENSION = 256
COMPRESSION_BLOCK_SIZE = 16
PARALLEL_METRICS_MIN_PIXELS = 200_000


@dataclass
class PreparedPair:
    image_a: Image.Image
    image_b: Image.Image
    resized_second: bool


def _prepare_sizes(
    first: CanonicalImage,
    second: CanonicalImage,
    config: FeatureConfig,
) -> PreparedPair:
    if first.image.size == second.image.size:
        return PreparedPair(first.image, second.image, False)
    if config.size_policy == "strict":
        raise SizeMismatchError(
            "规范化后的图片尺寸不同："
            f"{first.image.size[0]}x{first.image.size[1]} 与 "
            f"{second.image.size[0]}x{second.image.size[1]}。"
            "如业务允许缩放，请显式使用 resize-second-to-first。"
        )
    resized = second.image.resize(first.image.size, Image.Resampling.LANCZOS)
    return PreparedPair(first.image, resized, True)


def _histogram_quantile(histogram: np.ndarray, quantile: float) -> int:
    if not 0 <= quantile <= 1:
        raise ValueError("quantile 必须在 0..1 范围内")
    total = int(histogram.sum())
    if total == 0:
        return 0
    target = max(1, math.ceil(total * quantile))
    cumulative = np.cumsum(histogram, dtype=np.int64)
    return int(np.searchsorted(cumulative, target, side="left"))


def _full_resolution_pixel_metrics(
    image_a: Image.Image,
    image_b: Image.Image,
    tolerances: Iterable[int],
) -> dict[str, float]:
    channel_histogram = np.zeros(256, dtype=np.int64)
    pixel_histogram = np.zeros(256, dtype=np.int64)
    sum_squared_error = 0
    width, height = image_a.size

    for top in range(0, height, PIXEL_STRIP_HEIGHT):
        bottom = min(top + PIXEL_STRIP_HEIGHT, height)
        array_a = np.asarray(
            image_a.crop((0, top, width, bottom)),
            dtype=np.int16,
        )
        array_b = np.asarray(
            image_b.crop((0, top, width, bottom)),
            dtype=np.int16,
        )
        difference = array_a - array_b
        absolute = np.abs(difference)
        per_pixel = absolute.max(axis=2)
        channel_histogram += np.bincount(
            absolute.ravel(),
            minlength=256,
        )
        pixel_histogram += np.bincount(
            per_pixel.ravel(),
            minlength=256,
        )
        squared = np.square(difference, dtype=np.int32)
        sum_squared_error += int(squared.sum(dtype=np.int64))

    channel_count = width * height * 3
    pixel_count = width * height
    channel_values = np.arange(256, dtype=np.int64)
    sum_absolute_error = int(
        np.dot(channel_histogram, channel_values)
    )

    result: dict[str, float] = {
        "canonical_exact": float(pixel_histogram[0] == pixel_count),
        "exact_pixel_ratio": float(pixel_histogram[0] / pixel_count),
        "mae": float(sum_absolute_error / channel_count / 255.0),
        "rmse": float(
            math.sqrt(sum_squared_error / channel_count) / 255.0
        ),
        "channel_diff_p95": float(
            _histogram_quantile(channel_histogram, 0.95) / 255.0
        ),
        "channel_diff_p99": float(
            _histogram_quantile(channel_histogram, 0.99) / 255.0
        ),
        "max_channel_diff": float(
            np.flatnonzero(channel_histogram)[-1] / 255.0
        ),
    }

    for tolerance in tolerances:
        changed = int(pixel_histogram[tolerance + 1 :].sum())
        result[f"pixel_diff_ratio_gt_{tolerance}"] = float(
            changed / pixel_count
        )

    return result


def _resize_for_analysis(
    image: Image.Image,
    max_dimension: int,
) -> Image.Image:
    new_size = _analysis_size(image, max_dimension)
    if new_size == image.size:
        return image
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _analysis_size(
    image: Image.Image,
    max_dimension: int,
) -> tuple[int, int]:
    width, height = image.size
    longest = max(width, height)
    if longest <= max_dimension:
        return image.size
    scale = max_dimension / longest
    return (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )


def _exact_match_features(
    image: Image.Image,
    config: FeatureConfig,
) -> dict[str, float]:
    features = {
        "canonical_exact": 1.0,
        "exact_pixel_ratio": 1.0,
        "mae": 0.0,
        "rmse": 0.0,
        "channel_diff_p95": 0.0,
        "channel_diff_p99": 0.0,
        "max_channel_diff": 0.0,
        "ssim_gray": 1.0,
        "ssim_color": 1.0,
        "luminance_ncc": 1.0,
        "delta_e_mean": 0.0,
        "delta_e_p95": 0.0,
        "delta_e_p99": 0.0,
        "delta_e_ratio_gt_jnd": 0.0,
        "edge_mae": 0.0,
        "largest_changed_region_ratio": 0.0,
        "changed_bbox_ratio": 0.0,
        "analysis_scale": float(
            _analysis_size(
                image,
                config.analysis_max_dimension,
            )[0]
            / image.width
        ),
        "low_frequency_ssim": 1.0,
        "low_frequency_ncc": 1.0,
        "low_frequency_mae": 0.0,
        "low_frequency_block_mae_p95": 0.0,
        "low_frequency_block_mae_p99": 0.0,
        "low_frequency_block_mae_max": 0.0,
        "low_frequency_analysis_scale": float(
            _analysis_size(
                image,
                min(
                    config.analysis_max_dimension,
                    COMPRESSION_ANALYSIS_MAX_DIMENSION,
                ),
            )[0]
            / image.width
        ),
    }
    for tolerance in config.pixel_tolerances:
        features[f"pixel_diff_ratio_gt_{tolerance}"] = 0.0
    return features


def _safe_ssim(
    first: np.ndarray,
    second: np.ndarray,
    *,
    channel_axis: int | None,
) -> float:
    height, width = first.shape[:2]
    minimum_dimension = min(height, width)
    if minimum_dimension < 3:
        return float(1.0 - np.mean(np.abs(first - second)))
    window_size = min(7, minimum_dimension)
    if window_size % 2 == 0:
        window_size -= 1
    return float(
        structural_similarity(
            first,
            second,
            data_range=1.0,
            channel_axis=channel_axis,
            win_size=window_size,
        )
    )


def _normalized_correlation(first: np.ndarray, second: np.ndarray) -> float:
    centered_a = first - float(first.mean())
    centered_b = second - float(second.mean())
    denominator = math.sqrt(
        float(np.sum(centered_a * centered_a))
        * float(np.sum(centered_b * centered_b))
    )
    if denominator <= np.finfo(np.float64).eps:
        return 1.0 if np.array_equal(first, second) else 0.0
    return float(np.sum(centered_a * centered_b) / denominator)


def _mask_geometry(mask: np.ndarray) -> tuple[float, float]:
    pixel_count = mask.size
    changed_count = int(mask.sum())
    if changed_count == 0:
        return 0.0, 0.0

    labels = measure.label(mask, connectivity=2)
    component_sizes = np.bincount(labels.ravel())
    largest_component = (
        int(component_sizes[1:].max()) if component_sizes.size > 1 else 0
    )

    rows, columns = np.nonzero(mask)
    bounding_height = int(rows.max() - rows.min() + 1)
    bounding_width = int(columns.max() - columns.min() + 1)
    bounding_ratio = bounding_height * bounding_width / pixel_count
    return largest_component / pixel_count, float(bounding_ratio)


def _block_error_statistics(
    difference: np.ndarray,
    block_size: int,
) -> tuple[float, float, float]:
    height, width = difference.shape
    values: list[float] = []
    for top in range(0, height, block_size):
        bottom = min(top + block_size, height)
        for left in range(0, width, block_size):
            right = min(left + block_size, width)
            values.append(
                float(np.mean(difference[top:bottom, left:right]))
            )
    block_errors = np.asarray(values, dtype=np.float64)
    return (
        float(np.quantile(block_errors, 0.95)),
        float(np.quantile(block_errors, 0.99)),
        float(np.max(block_errors)),
    )


def _compression_robust_metrics(
    image_a: Image.Image,
    image_b: Image.Image,
    config: FeatureConfig,
) -> dict[str, float]:
    """
    Measure low-frequency structure after strong downsampling and smoothing.

    JPEG/WebP quantization, chroma subsampling and repeated encoding mostly
    affect high-frequency detail. Real content edits survive this transform and
    create localized block errors, so both global SSIM and block maxima are
    reported.
    """

    max_dimension = min(
        config.analysis_max_dimension,
        COMPRESSION_ANALYSIS_MAX_DIMENSION,
    )
    compressed_a = _resize_for_analysis(image_a, max_dimension)
    compressed_b = _resize_for_analysis(image_b, max_dimension)
    rgb_a = np.asarray(compressed_a, dtype=np.float32) / 255.0
    rgb_b = np.asarray(compressed_b, dtype=np.float32) / 255.0
    gray_a = color.rgb2gray(rgb_a)
    gray_b = color.rgb2gray(rgb_b)
    low_frequency_a = filters.gaussian(
        gray_a,
        sigma=1.0,
        preserve_range=True,
    )
    low_frequency_b = filters.gaussian(
        gray_b,
        sigma=1.0,
        preserve_range=True,
    )
    absolute = np.abs(low_frequency_a - low_frequency_b)
    block_size = min(
        COMPRESSION_BLOCK_SIZE,
        absolute.shape[0],
        absolute.shape[1],
    )
    block_p95, block_p99, block_max = _block_error_statistics(
        absolute,
        max(1, block_size),
    )
    return {
        "low_frequency_ssim": _safe_ssim(
            low_frequency_a,
            low_frequency_b,
            channel_axis=None,
        ),
        "low_frequency_ncc": _normalized_correlation(
            low_frequency_a,
            low_frequency_b,
        ),
        "low_frequency_mae": float(np.mean(absolute)),
        "low_frequency_block_mae_p95": block_p95,
        "low_frequency_block_mae_p99": block_p99,
        "low_frequency_block_mae_max": block_max,
        "low_frequency_analysis_scale": float(
            compressed_a.width / image_a.width
        ),
    }


def _perceptual_metrics(
    image_a: Image.Image,
    image_b: Image.Image,
    config: FeatureConfig,
) -> dict[str, float]:
    analysis_a = _resize_for_analysis(
        image_a,
        config.analysis_max_dimension,
    )
    analysis_b = _resize_for_analysis(
        image_b,
        config.analysis_max_dimension,
    )

    rgb_a = np.asarray(analysis_a, dtype=np.float32) / 255.0
    rgb_b = np.asarray(analysis_b, dtype=np.float32) / 255.0
    gray_a = color.rgb2gray(rgb_a)
    gray_b = color.rgb2gray(rgb_b)

    lab_a = color.rgb2lab(rgb_a)
    lab_b = color.rgb2lab(rgb_b)
    delta_e = color.deltaE_ciede2000(lab_a, lab_b)
    changed_mask = delta_e > config.perceptual_delta_e_threshold
    largest_component_ratio, bounding_ratio = _mask_geometry(changed_mask)

    edge_a = filters.sobel(gray_a)
    edge_b = filters.sobel(gray_b)

    return {
        "ssim_gray": _safe_ssim(
            gray_a,
            gray_b,
            channel_axis=None,
        ),
        "ssim_color": _safe_ssim(
            rgb_a,
            rgb_b,
            channel_axis=2,
        ),
        "luminance_ncc": _normalized_correlation(gray_a, gray_b),
        "delta_e_mean": float(np.mean(delta_e)),
        "delta_e_p95": float(np.quantile(delta_e, 0.95)),
        "delta_e_p99": float(np.quantile(delta_e, 0.99)),
        "delta_e_ratio_gt_jnd": float(np.mean(changed_mask)),
        "edge_mae": float(np.mean(np.abs(edge_a - edge_b))),
        "largest_changed_region_ratio": float(largest_component_ratio),
        "changed_bbox_ratio": bounding_ratio,
        "analysis_scale": float(analysis_a.width / image_a.width),
    }


def extract_features(
    first: CanonicalImage,
    second: CanonicalImage,
    config: FeatureConfig,
    *,
    executor: Executor | None = None,
) -> tuple[dict[str, float], PreparedPair]:
    config.validate()
    prepared = _prepare_sizes(first, second, config)
    if (
        not prepared.resized_second
        and first.metadata.canonical_sha256
        == second.metadata.canonical_sha256
    ):
        features = _exact_match_features(prepared.image_a, config)
    elif prepared.image_a.width * prepared.image_a.height < (
        PARALLEL_METRICS_MIN_PIXELS
    ):
        features = _full_resolution_pixel_metrics(
            prepared.image_a,
            prepared.image_b,
            config.pixel_tolerances,
        )
        features.update(
            _perceptual_metrics(
                prepared.image_a,
                prepared.image_b,
                config,
            )
        )
        features.update(
            _compression_robust_metrics(
                prepared.image_a,
                prepared.image_b,
                config,
            )
        )
    else:
        if executor is None:
            with ThreadPoolExecutor(
                max_workers=3,
                thread_name_prefix="image-consistency",
            ) as local_executor:
                features = _extract_parallel_metric_groups(
                    prepared,
                    config,
                    local_executor,
                )
        else:
            features = _extract_parallel_metric_groups(
                prepared,
                config,
                executor,
            )
    features["second_image_resized"] = float(prepared.resized_second)
    return features, prepared


def _extract_parallel_metric_groups(
    prepared: PreparedPair,
    config: FeatureConfig,
    executor: Executor,
) -> dict[str, float]:
    full_resolution_future = executor.submit(
        _full_resolution_pixel_metrics,
        prepared.image_a,
        prepared.image_b,
        config.pixel_tolerances,
    )
    perceptual_future = executor.submit(
        _perceptual_metrics,
        prepared.image_a,
        prepared.image_b,
        config,
    )
    compression_future = executor.submit(
        _compression_robust_metrics,
        prepared.image_a,
        prepared.image_b,
        config,
    )
    features = full_resolution_future.result()
    features.update(perceptual_future.result())
    features.update(compression_future.result())
    return features


def feature_vector(
    features: dict[str, float],
    feature_names: list[str],
) -> np.ndarray:
    missing = [name for name in feature_names if name not in features]
    if missing:
        raise ValueError(f"缺少模型特征：{', '.join(missing)}")
    return np.asarray([features[name] for name in feature_names], dtype=float)


def save_diff_image(
    image_a: Image.Image,
    image_b: Image.Image,
    output_path: str | Path,
    *,
    pixel_tolerance: int,
) -> Path:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    raw_difference = ImageChops.difference(image_a, image_b)
    channels = raw_difference.split()
    maximum = ImageChops.lighter(
        ImageChops.lighter(channels[0], channels[1]),
        channels[2],
    )
    mask = maximum.point(
        lambda value: 255 if value > pixel_tolerance else 0
    )

    base = Image.blend(image_a, image_b, 0.5)
    base = ImageEnhance.Brightness(base).enhance(0.45)
    highlighted = Image.new("RGB", base.size, (255, 48, 64))
    visualization = Image.composite(highlighted, base, mask)

    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    save_format = Image.registered_extensions().get(
        path.suffix.lower(),
        "PNG",
    )
    visualization.save(temporary, format=save_format)
    temporary.replace(path)
    return path
