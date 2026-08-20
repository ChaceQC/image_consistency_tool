from __future__ import annotations

from concurrent.futures import Executor
from pathlib import Path
from typing import TYPE_CHECKING

from .decision import decide_with_profile
from .image_io import load_canonical_image
from .metrics import FEATURE_SCHEMA, extract_features, save_diff_image
from .types import (
    CanonicalizationConfig,
    ComparisonResult,
    Decision,
    FeatureConfig,
)

if TYPE_CHECKING:
    from .probability import ProbabilityModel


def _resolve_configs(
    canonicalization: CanonicalizationConfig | None,
    feature_config: FeatureConfig | None,
    probability_model: ProbabilityModel | None,
) -> tuple[CanonicalizationConfig, FeatureConfig]:
    if probability_model is not None:
        if canonicalization is not None or feature_config is not None:
            raise ValueError(
                "概率模型已固定 canonicalization 和 feature_config；"
                "调用时不要覆盖这些配置"
            )
        resolved_canonicalization = probability_model.canonicalization
        resolved_feature_config = probability_model.feature_config
    else:
        resolved_canonicalization = (
            canonicalization or CanonicalizationConfig()
        )
        resolved_feature_config = feature_config or FeatureConfig()

    resolved_canonicalization.validate()
    resolved_feature_config.validate()
    return resolved_canonicalization, resolved_feature_config


def compare_images(
    image_a: str | Path,
    image_b: str | Path,
    *,
    canonicalization: CanonicalizationConfig | None = None,
    feature_config: FeatureConfig | None = None,
    threshold_profile: str = "balanced",
    probability_model: ProbabilityModel | None = None,
    probability_threshold: float | None = None,
    diff_output: str | Path | None = None,
    diff_pixel_tolerance: int = 8,
) -> ComparisonResult:
    if probability_model is None and probability_threshold is not None:
        raise ValueError(
            "probability_threshold 只能与 probability_model 一起使用"
        )
    canonicalization, feature_config = _resolve_configs(
        canonicalization,
        feature_config,
        probability_model,
    )
    if not 0 <= diff_pixel_tolerance <= 255:
        raise ValueError("diff_pixel_tolerance 必须在 0..255 范围内")

    first = load_canonical_image(image_a, canonicalization)
    second = load_canonical_image(image_b, canonicalization)
    return _compare_loaded_images(
        first,
        second,
        canonicalization=canonicalization,
        feature_config=feature_config,
        threshold_profile=threshold_profile,
        probability_model=probability_model,
        probability_threshold=probability_threshold,
        diff_output=diff_output,
        diff_pixel_tolerance=diff_pixel_tolerance,
    )


def _compare_loaded_images(
    first: CanonicalImage,
    second: CanonicalImage,
    *,
    canonicalization: CanonicalizationConfig,
    feature_config: FeatureConfig,
    threshold_profile: str,
    probability_model: ProbabilityModel | None,
    probability_threshold: float | None,
    diff_output: str | Path | None,
    diff_pixel_tolerance: int,
    metric_executor: Executor | None = None,
) -> ComparisonResult:
    if not 0 <= diff_pixel_tolerance <= 255:
        raise ValueError("diff_pixel_tolerance 必须在 0..255 范围内")
    features, prepared = extract_features(
        first,
        second,
        feature_config,
        executor=metric_executor,
    )

    if probability_model is None:
        decision = decide_with_profile(features, threshold_profile)
    else:
        probability = probability_model.predict_probability(features)
        threshold = (
            probability_model.threshold
            if probability_threshold is None
            else probability_threshold
        )
        if not 0 <= threshold <= 1:
            raise ValueError("probability_threshold 必须在 0..1 范围内")
        equivalent = probability >= threshold
        decision = Decision(
            equivalent=equivalent,
            method="calibrated-model",
            profile=None,
            path=None,
            probability=probability,
            threshold=threshold,
            failed_checks=(
                []
                if equivalent
                else [
                    f"same_probability={probability:.8g} "
                    f"未满足 >= {threshold:.8g}"
                ]
            ),
        )

    saved_diff: str | None = None
    if diff_output is not None:
        saved_diff = str(
            save_diff_image(
                prepared.image_a,
                prepared.image_b,
                diff_output,
                pixel_tolerance=diff_pixel_tolerance,
            )
        )

    preprocessing = {
        "canonicalization": canonicalization.to_dict(),
        "feature_config": feature_config.to_dict(),
        "second_image_resized": prepared.resized_second,
        "probability_model_schema": (
            probability_model.payload["schema"]
            if probability_model is not None
            else None
        ),
    }
    return ComparisonResult(
        image_a=first.metadata,
        image_b=second.metadata,
        feature_schema=FEATURE_SCHEMA,
        features=features,
        decision=decision,
        preprocessing=preprocessing,
        diff_output=saved_diff,
    )
