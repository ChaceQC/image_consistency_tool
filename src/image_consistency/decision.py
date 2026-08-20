from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .types import Decision


Operator = Literal["min", "max"]


@dataclass(frozen=True)
class ThresholdCheck:
    feature: str
    operator: Operator
    threshold: float

    def evaluate(self, features: dict[str, float]) -> tuple[bool, str]:
        value = features[self.feature]
        if self.operator == "min":
            passed = value >= self.threshold
            symbol = ">="
        else:
            passed = value <= self.threshold
            symbol = "<="
        message = (
            f"{self.feature}={value:.8g} 未满足 "
            f"{symbol} {self.threshold:.8g}"
        )
        return passed, message


@dataclass(frozen=True)
class ThresholdPath:
    name: str
    checks: tuple[ThresholdCheck, ...]


@dataclass(frozen=True)
class ThresholdProfile:
    name: str
    description: str
    paths: tuple[ThresholdPath, ...]


THRESHOLD_PROFILES: dict[str, ThresholdProfile] = {
    "exact": ThresholdProfile(
        name="exact",
        description="规范化到相同 sRGB 背景后，要求每个像素完全相同",
        paths=(
            ThresholdPath(
                name="exact-pixels",
                checks=(
                    ThresholdCheck("canonical_exact", "min", 1.0),
                ),
            ),
        ),
    ),
    "strict": ThresholdProfile(
        name="strict",
        description="适合 UI 截图、文档渲染和小改动敏感的严格比较",
        paths=(
            ThresholdPath(
                name="strict-detail",
                checks=(
                    ThresholdCheck("ssim_gray", "min", 0.995),
                    ThresholdCheck("ssim_color", "min", 0.995),
                    ThresholdCheck("mae", "max", 0.006),
                    ThresholdCheck("pixel_diff_ratio_gt_4", "max", 0.02),
                    ThresholdCheck("delta_e_p95", "max", 2.5),
                    ThresholdCheck("edge_mae", "max", 0.008),
                ),
            ),
        ),
    ),
    "balanced": ThresholdProfile(
        name="balanced",
        description="适合常规 PNG/JPEG/WebP 重编码后的同内容判断",
        paths=(
            ThresholdPath(
                name="balanced-detail",
                checks=(
                    ThresholdCheck("ssim_gray", "min", 0.990),
                    ThresholdCheck("ssim_color", "min", 0.985),
                    ThresholdCheck("luminance_ncc", "min", 0.990),
                    ThresholdCheck("mae", "max", 0.015),
                    ThresholdCheck("pixel_diff_ratio_gt_8", "max", 0.08),
                    ThresholdCheck("delta_e_p95", "max", 5.0),
                    ThresholdCheck("edge_mae", "max", 0.015),
                ),
            ),
        ),
    ),
    "photographic": ThresholdProfile(
        name="photographic",
        description=(
            "适合照片在 JPEG/WebP 间单次或多次有损重编码；"
            "同时检查原始细节路径与压缩稳健的低频结构路径"
        ),
        paths=(
            ThresholdPath(
                name="photographic-detail",
                checks=(
                    ThresholdCheck("ssim_gray", "min", 0.970),
                    ThresholdCheck("ssim_color", "min", 0.960),
                    ThresholdCheck("luminance_ncc", "min", 0.980),
                    ThresholdCheck("mae", "max", 0.035),
                    ThresholdCheck(
                        "pixel_diff_ratio_gt_12",
                        "max",
                        0.30,
                    ),
                    ThresholdCheck("delta_e_p95", "max", 10.0),
                    ThresholdCheck("edge_mae", "max", 0.030),
                ),
            ),
            ThresholdPath(
                name="photographic-compression-robust",
                checks=(
                    ThresholdCheck("low_frequency_ssim", "min", 0.995),
                    ThresholdCheck("low_frequency_ncc", "min", 0.995),
                    ThresholdCheck("low_frequency_mae", "max", 0.006),
                    ThresholdCheck(
                        "low_frequency_block_mae_p99",
                        "max",
                        0.008,
                    ),
                    ThresholdCheck(
                        "low_frequency_block_mae_max",
                        "max",
                        0.010,
                    ),
                ),
            ),
        ),
    ),
}


def decide_with_profile(
    features: dict[str, float],
    profile_name: str,
) -> Decision:
    try:
        profile = THRESHOLD_PROFILES[profile_name]
    except KeyError as exc:
        names = ", ".join(sorted(THRESHOLD_PROFILES))
        raise ValueError(f"未知阈值配置 {profile_name!r}；可选值：{names}") from exc

    path_failures: list[tuple[str, list[str]]] = []
    for path in profile.paths:
        failures: list[str] = []
        for check in path.checks:
            passed, failure = check.evaluate(features)
            if not passed:
                failures.append(failure)
        if not failures:
            return Decision(
                equivalent=True,
                method="threshold-profile",
                profile=profile.name,
                path=path.name,
                probability=None,
                threshold=None,
                failed_checks=[],
            )
        path_failures.append((path.name, failures))

    best_path_name, best_failures = min(
        path_failures,
        key=lambda item: (len(item[1]), item[0]),
    )
    return Decision(
        equivalent=False,
        method="threshold-profile",
        profile=profile.name,
        path=best_path_name,
        probability=None,
        threshold=None,
        failed_checks=[
            f"{best_path_name}: {failure}"
            for failure in best_failures
        ],
    )
