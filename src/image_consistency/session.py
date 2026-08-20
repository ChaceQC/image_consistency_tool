from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any

from .compare import _compare_loaded_images, _resolve_configs
from .image_io import load_canonical_image
from .types import (
    CanonicalImage,
    CanonicalizationConfig,
    ComparisonResult,
    FeatureConfig,
    absolute_path,
)

if TYPE_CHECKING:
    from .probability import ProbabilityModel


DEFAULT_CACHE_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_CACHE_MAX_ENTRIES = 32


@dataclass
class _CacheEntry:
    signature: tuple[int, int, int]
    image: CanonicalImage
    estimated_bytes: int


class ComparisonSession:
    """
    Reusable in-process comparison session.

    Decoded canonical images are cached by resolved path and file stat
    signature. The cache is bounded by both entry count and estimated RGB
    bytes. A persistent worker pool is reused for the three independent metric
    groups.
    """

    def __init__(
        self,
        *,
        canonicalization: CanonicalizationConfig | None = None,
        feature_config: FeatureConfig | None = None,
        threshold_profile: str = "balanced",
        probability_model: ProbabilityModel | None = None,
        probability_threshold: float | None = None,
        cache_max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
        cache_max_entries: int = DEFAULT_CACHE_MAX_ENTRIES,
        metric_workers: int = 3,
    ) -> None:
        if cache_max_bytes < 0:
            raise ValueError("cache_max_bytes 不能小于 0")
        if cache_max_entries < 0:
            raise ValueError("cache_max_entries 不能小于 0")
        if metric_workers < 1:
            raise ValueError("metric_workers 必须大于 0")

        (
            self.canonicalization,
            self.feature_config,
        ) = _resolve_configs(
            canonicalization,
            feature_config,
            probability_model,
        )
        self.threshold_profile = threshold_profile
        self.probability_model = probability_model
        self.probability_threshold = probability_threshold
        self.cache_max_bytes = cache_max_bytes
        self.cache_max_entries = cache_max_entries

        self._cache: OrderedDict[Path, _CacheEntry] = OrderedDict()
        self._cache_bytes = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._lock = RLock()
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=metric_workers,
            thread_name_prefix="image-consistency-session",
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("ComparisonSession 已关闭")

    @staticmethod
    def _file_signature(path: Path) -> tuple[int, int, int] | None:
        try:
            stat_result = path.stat()
        except OSError:
            return None
        if not path.is_file():
            return None
        return (
            int(stat_result.st_size),
            int(stat_result.st_mtime_ns),
            int(stat_result.st_ctime_ns),
        )

    def prepare(self, source: str | Path) -> CanonicalImage:
        self._ensure_open()
        path = absolute_path(source)
        signature = self._file_signature(path)

        if signature is not None:
            with self._lock:
                entry = self._cache.get(path)
                if entry is not None and entry.signature == signature:
                    self._cache.move_to_end(path)
                    self._cache_hits += 1
                    return entry.image

        image = load_canonical_image(path, self.canonicalization)
        with self._lock:
            self._cache_misses += 1

        if (
            signature is None
            or self.cache_max_bytes == 0
            or self.cache_max_entries == 0
        ):
            return image

        current_signature = self._file_signature(path)
        if current_signature != signature:
            image = load_canonical_image(path, self.canonicalization)
            signature = current_signature
        if signature is None:
            return image

        estimated_bytes = image.image.width * image.image.height * 3
        if estimated_bytes > self.cache_max_bytes:
            return image

        with self._lock:
            previous = self._cache.pop(path, None)
            if previous is not None:
                self._cache_bytes -= previous.estimated_bytes
            self._cache[path] = _CacheEntry(
                signature=signature,
                image=image,
                estimated_bytes=estimated_bytes,
            )
            self._cache_bytes += estimated_bytes
            self._evict_if_needed()
        return image

    def _evict_if_needed(self) -> None:
        while self._cache and (
            len(self._cache) > self.cache_max_entries
            or self._cache_bytes > self.cache_max_bytes
        ):
            _, entry = self._cache.popitem(last=False)
            self._cache_bytes -= entry.estimated_bytes

    def compare(
        self,
        image_a: str | Path,
        image_b: str | Path,
        *,
        threshold_profile: str | None = None,
        probability_threshold: float | None = None,
        diff_output: str | Path | None = None,
        diff_pixel_tolerance: int = 8,
    ) -> ComparisonResult:
        first = self.prepare(image_a)
        second = self.prepare(image_b)
        return self.compare_prepared(
            first,
            second,
            threshold_profile=threshold_profile,
            probability_threshold=probability_threshold,
            diff_output=diff_output,
            diff_pixel_tolerance=diff_pixel_tolerance,
        )

    def compare_prepared(
        self,
        first: CanonicalImage,
        second: CanonicalImage,
        *,
        threshold_profile: str | None = None,
        probability_threshold: float | None = None,
        diff_output: str | Path | None = None,
        diff_pixel_tolerance: int = 8,
    ) -> ComparisonResult:
        self._ensure_open()
        return _compare_loaded_images(
            first,
            second,
            canonicalization=self.canonicalization,
            feature_config=self.feature_config,
            threshold_profile=(
                threshold_profile or self.threshold_profile
            ),
            probability_model=self.probability_model,
            probability_threshold=(
                self.probability_threshold
                if probability_threshold is None
                else probability_threshold
            ),
            diff_output=diff_output,
            diff_pixel_tolerance=diff_pixel_tolerance,
            metric_executor=self._executor,
        )

    def cache_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._cache),
                "estimated_bytes": self._cache_bytes,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "max_entries": self.cache_max_entries,
                "max_bytes": self.cache_max_bytes,
            }

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_bytes = 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cache.clear()
            self._cache_bytes = 0
        self._executor.shutdown(wait=True)

    def __enter__(self) -> ComparisonSession:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()
