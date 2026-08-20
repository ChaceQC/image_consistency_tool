from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


SizePolicy = Literal["strict", "resize-second-to-first"]
FramePolicy = Literal["reject", "first", "index"]


@dataclass(frozen=True)
class CanonicalizationConfig:
    """Controls deterministic decoding into an 8-bit sRGB canvas."""

    background_rgb: tuple[int, int, int] = (255, 255, 255)
    max_pixels: int = 40_000_000
    frame_policy: FramePolicy = "reject"
    frame_index: int = 0
    invalid_icc_policy: Literal["reject", "fallback"] = "fallback"

    def validate(self) -> None:
        if len(self.background_rgb) != 3 or any(
            value < 0 or value > 255 for value in self.background_rgb
        ):
            raise ValueError("background_rgb 必须由三个 0..255 整数组成")
        if self.max_pixels <= 0:
            raise ValueError("max_pixels 必须大于 0")
        if self.frame_index < 0:
            raise ValueError("frame_index 不能小于 0")
        if self.frame_policy != "index" and self.frame_index != 0:
            raise ValueError("只有 frame_policy=index 时才能设置非零 frame_index")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["background_rgb"] = list(self.background_rgb)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CanonicalizationConfig":
        copied = dict(data)
        copied["background_rgb"] = tuple(copied["background_rgb"])
        config = cls(**copied)
        config.validate()
        return config


@dataclass(frozen=True)
class FeatureConfig:
    """Controls comparison behavior and versioned model features."""

    size_policy: SizePolicy = "strict"
    analysis_max_dimension: int = 512
    perceptual_delta_e_threshold: float = 2.3
    pixel_tolerances: tuple[int, ...] = (1, 2, 4, 8, 12)

    def validate(self) -> None:
        if self.analysis_max_dimension < 32:
            raise ValueError("analysis_max_dimension 不能小于 32")
        if self.perceptual_delta_e_threshold <= 0:
            raise ValueError("perceptual_delta_e_threshold 必须大于 0")
        if not self.pixel_tolerances:
            raise ValueError("pixel_tolerances 不能为空")
        if tuple(sorted(set(self.pixel_tolerances))) != self.pixel_tolerances:
            raise ValueError("pixel_tolerances 必须严格递增且不能重复")
        if any(value < 0 or value > 255 for value in self.pixel_tolerances):
            raise ValueError("pixel_tolerances 必须在 0..255 范围内")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pixel_tolerances"] = list(self.pixel_tolerances)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureConfig":
        copied = dict(data)
        copied["pixel_tolerances"] = tuple(copied["pixel_tolerances"])
        config = cls(**copied)
        config.validate()
        return config


@dataclass
class ImageMetadata:
    source_path: str
    source_sha256: str
    source_format: str
    source_mode: str
    source_size: tuple[int, int]
    canonical_size: tuple[int, int]
    canonical_sha256: str
    frame_count: int
    selected_frame: int
    animated: bool
    had_alpha: bool
    exif_orientation: int | None
    exif_transposed: bool
    embedded_icc: bool
    icc_converted_to_srgb: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_size"] = list(self.source_size)
        data["canonical_size"] = list(self.canonical_size)
        return data


@dataclass
class CanonicalImage:
    image: Any
    metadata: ImageMetadata


@dataclass
class Decision:
    equivalent: bool
    method: Literal["threshold-profile", "calibrated-model"]
    profile: str | None
    path: str | None
    probability: float | None
    threshold: float | None
    failed_checks: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ComparisonResult:
    image_a: ImageMetadata
    image_b: ImageMetadata
    feature_schema: str
    features: dict[str, float]
    decision: Decision
    preprocessing: dict[str, Any]
    diff_output: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_a": self.image_a.to_dict(),
            "image_b": self.image_b.to_dict(),
            "feature_schema": self.feature_schema,
            "features": self.features,
            "decision": self.decision.to_dict(),
            "preprocessing": self.preprocessing,
            "diff_output": self.diff_output,
        }


def absolute_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()
