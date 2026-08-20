from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterable

import numpy as np

from .session import ComparisonSession
from .sscd import (
    DescriptorEncoder,
    SSCDEncoder,
)
from .types import (
    CanonicalImage,
    CanonicalizationConfig,
    ComparisonResult,
    FeatureConfig,
    absolute_path,
)


DEFAULT_SSCD_SIMILARITY_THRESHOLD = 0.75
DEFAULT_MAX_CANDIDATES = 32
DEFAULT_INDEX_CAPACITY = 64


@dataclass(frozen=True)
class QueueEntry:
    item_id: str
    source_path: str
    canonical_sha256: str
    canonical_size: tuple[int, int]
    descriptor_schema: str

    def to_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "source_path": self.source_path,
            "canonical_sha256": self.canonical_sha256,
            "canonical_size": list(self.canonical_size),
            "descriptor_schema": self.descriptor_schema,
        }


@dataclass
class QueueCheckResult:
    matched: bool
    added: bool
    incoming_path: str
    entry: QueueEntry | None
    matched_entry: QueueEntry | None
    comparison: ComparisonResult | None
    exact_hash_match: bool
    sscd_candidates: int
    sscd_similarity: float | None
    confirmed_comparisons: int
    queue_size: int

    def to_dict(self) -> dict[str, object]:
        return {
            "matched": self.matched,
            "added": self.added,
            "incoming_path": self.incoming_path,
            "entry": self.entry.to_dict() if self.entry else None,
            "matched_entry": (
                self.matched_entry.to_dict()
                if self.matched_entry
                else None
            ),
            "comparison": (
                self.comparison.to_dict()
                if self.comparison
                else None
            ),
            "exact_hash_match": self.exact_hash_match,
            "sscd_candidates": self.sscd_candidates,
            "sscd_similarity": self.sscd_similarity,
            "confirmed_comparisons": self.confirmed_comparisons,
            "queue_size": self.queue_size,
        }


class PhotoQueueIndex:
    """
    Incremental photo-copy index backed by SSCD descriptors.

    Each incoming image is canonicalized and embedded once. Historical
    descriptors are searched with vectorized cosine similarity. Normalized
    pixel hashes still provide a zero-inference exact-match shortcut.
    """

    def __init__(
        self,
        *,
        canonicalization: CanonicalizationConfig | None = None,
        feature_config: FeatureConfig | None = None,
        threshold_profile: str = "photographic",
        sscd_encoder: DescriptorEncoder | None = None,
        sscd_similarity_threshold: float = (
            DEFAULT_SSCD_SIMILARITY_THRESHOLD
        ),
        verify_with_metrics: bool = False,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
        session: ComparisonSession | None = None,
        initial_capacity: int = DEFAULT_INDEX_CAPACITY,
    ) -> None:
        if not -1.0 <= sscd_similarity_threshold <= 1.0:
            raise ValueError(
                "sscd_similarity_threshold 必须在 -1..1 范围内"
            )
        if max_candidates < 1:
            raise ValueError("max_candidates 必须大于 0")
        if initial_capacity < 1:
            raise ValueError("initial_capacity 必须大于 0")
        if session is not None and canonicalization is not None:
            raise ValueError(
                "传入 session 时不要同时传 canonicalization"
            )
        if session is not None and feature_config is not None:
            raise ValueError(
                "传入 session 时不要同时传 feature_config"
            )

        self.threshold_profile = threshold_profile
        self.sscd_similarity_threshold = (
            sscd_similarity_threshold
        )
        self.verify_with_metrics = verify_with_metrics
        self.max_candidates = max_candidates

        self._owns_session = session is None
        if feature_config is None and session is None:
            feature_config = FeatureConfig(
                size_policy="resize-second-to-first"
            )
        self.session = session or ComparisonSession(
            canonicalization=canonicalization,
            feature_config=feature_config,
            threshold_profile=threshold_profile,
        )

        self._owns_encoder = sscd_encoder is None
        self.sscd_encoder = sscd_encoder or SSCDEncoder()
        if self.sscd_encoder.dimension < 1:
            raise ValueError("SSCD 描述符维度必须大于 0")

        self._entries: list[QueueEntry] = []
        self._item_ids: dict[str, int] = {}
        self._canonical_hashes: dict[str, list[int]] = {}
        self._capacity = initial_capacity
        self._descriptors = np.empty(
            (
                self._capacity,
                self.sscd_encoder.dimension,
            ),
            dtype=np.float32,
        )
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PhotoQueueIndex 已关闭")

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[QueueEntry, ...]:
        return tuple(self._entries)

    def _ensure_capacity(self, required: int) -> None:
        if required <= self._capacity:
            return
        new_capacity = max(required, self._capacity * 2)
        descriptors = np.empty(
            (
                new_capacity,
                self.sscd_encoder.dimension,
            ),
            dtype=np.float32,
        )
        current = len(self._entries)
        descriptors[:current] = self._descriptors[:current]
        self._descriptors = descriptors
        self._capacity = new_capacity

    def _normalize_descriptor(
        self,
        descriptor: np.ndarray,
    ) -> np.ndarray:
        array = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        if array.size != self.sscd_encoder.dimension:
            raise ValueError(
                "SSCD 描述符维度不正确："
                f"expected={self.sscd_encoder.dimension} "
                f"actual={array.size}"
            )
        if not np.isfinite(array).all():
            raise ValueError("SSCD 描述符包含非有限数值")
        norm = float(np.linalg.norm(array))
        if norm <= np.finfo(np.float32).eps:
            raise ValueError("SSCD 描述符范数为 0")
        return np.ascontiguousarray(array / norm, dtype=np.float32)

    def _make_entry(
        self,
        image: CanonicalImage,
        source: str | Path,
        item_id: str | None,
    ) -> QueueEntry:
        source_path = str(absolute_path(source))
        resolved_item_id = item_id or source_path
        return QueueEntry(
            item_id=resolved_item_id,
            source_path=source_path,
            canonical_sha256=image.metadata.canonical_sha256,
            canonical_size=image.metadata.canonical_size,
            descriptor_schema=self.sscd_encoder.descriptor_schema,
        )

    def _append_entry(
        self,
        entry: QueueEntry,
        descriptor: np.ndarray | None,
    ) -> QueueEntry:
        if entry.item_id in self._item_ids:
            raise ValueError(f"队列 item_id 已存在：{entry.item_id}")
        index = len(self._entries)
        self._ensure_capacity(index + 1)
        if descriptor is None:
            self._descriptors[index] = 0.0
            self._descriptors[index, 0] = 1.0
        else:
            self._descriptors[index] = self._normalize_descriptor(
                descriptor
            )
        self._entries.append(entry)
        self._item_ids[entry.item_id] = index
        self._canonical_hashes.setdefault(
            entry.canonical_sha256,
            [],
        ).append(index)
        return entry

    def add(
        self,
        source: str | Path,
        *,
        item_id: str | None = None,
    ) -> QueueEntry:
        self._ensure_open()
        image = self.session.prepare(source)
        descriptor = (
            None
            if self.threshold_profile == "exact"
            else self.sscd_encoder.encode(image.image)
        )
        entry = self._make_entry(image, source, item_id)
        return self._append_entry(entry, descriptor)

    def add_many(
        self,
        sources: Iterable[str | Path],
        *,
        batch_size: int | None = None,
    ) -> list[QueueEntry]:
        self._ensure_open()
        effective_batch_size = (
            self.sscd_encoder.batch_size
            if batch_size is None
            else batch_size
        )
        if effective_batch_size < 1:
            raise ValueError("batch_size 必须大于 0")

        source_iterator = iter(sources)
        entries: list[QueueEntry] = []
        while True:
            source_batch = list(
                islice(
                    source_iterator,
                    effective_batch_size,
                )
            )
            if not source_batch:
                break
            image_batch = [
                self.session.prepare(source)
                for source in source_batch
            ]
            descriptors = (
                None
                if self.threshold_profile == "exact"
                else self.sscd_encoder.encode_many(
                    (image.image for image in image_batch),
                    batch_size=effective_batch_size,
                )
            )
            descriptor_rows = (
                [None] * len(image_batch)
                if descriptors is None
                else descriptors
            )
            for source, image, descriptor in zip(
                source_batch,
                image_batch,
                descriptor_rows,
                strict=True,
            ):
                entry = self._make_entry(image, source, None)
                entries.append(
                    self._append_entry(entry, descriptor)
                )
        return entries

    def add_precomputed(
        self,
        source: str | Path,
        descriptor: np.ndarray,
        *,
        item_id: str | None = None,
    ) -> QueueEntry:
        self._ensure_open()
        image = self.session.prepare(source)
        entry = self._make_entry(image, source, item_id)
        return self._append_entry(entry, descriptor)

    def _exact_match(
        self,
        image: CanonicalImage,
        source_path: str,
    ) -> QueueCheckResult | None:
        exact_indices = self._canonical_hashes.get(
            image.metadata.canonical_sha256,
            [],
        )
        if not exact_indices:
            return None
        matched_entry = self._entries[exact_indices[0]]
        return QueueCheckResult(
            matched=True,
            added=False,
            incoming_path=source_path,
            entry=None,
            matched_entry=matched_entry,
            comparison=None,
            exact_hash_match=True,
            sscd_candidates=0,
            sscd_similarity=None,
            confirmed_comparisons=0,
            queue_size=len(self),
        )

    def _candidate_indices(
        self,
        descriptor: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        count = len(self._entries)
        if count == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
                0,
            )
        query = self._normalize_descriptor(descriptor)
        similarities = self._descriptors[:count] @ query
        candidates = np.flatnonzero(
            similarities >= self.sscd_similarity_threshold
        )
        if candidates.size == 0:
            return (
                candidates,
                np.empty(0, dtype=np.float32),
                0,
            )
        candidate_count = int(candidates.size)
        order = np.argsort(
            similarities[candidates],
            kind="stable",
        )[::-1]
        candidates = candidates[order]
        candidate_similarities = similarities[candidates]
        return (
            candidates[: self.max_candidates],
            candidate_similarities[: self.max_candidates],
            candidate_count,
        )

    def _search_descriptor(
        self,
        image: CanonicalImage,
        source_path: str,
        descriptor: np.ndarray,
    ) -> QueueCheckResult:
        (
            candidates,
            similarities,
            candidate_count,
        ) = self._candidate_indices(
            descriptor
        )
        if candidates.size == 0:
            return QueueCheckResult(
                matched=False,
                added=False,
                incoming_path=source_path,
                entry=None,
                matched_entry=None,
                comparison=None,
                exact_hash_match=False,
                sscd_candidates=0,
                sscd_similarity=None,
                confirmed_comparisons=0,
                queue_size=len(self),
            )

        if not self.verify_with_metrics:
            index = int(candidates[0])
            return QueueCheckResult(
                matched=True,
                added=False,
                incoming_path=source_path,
                entry=None,
                matched_entry=self._entries[index],
                comparison=None,
                exact_hash_match=False,
                sscd_candidates=candidate_count,
                sscd_similarity=float(similarities[0]),
                confirmed_comparisons=0,
                queue_size=len(self),
            )

        confirmed_comparisons = 0
        for candidate_index, similarity in zip(
            candidates,
            similarities,
            strict=True,
        ):
            entry = self._entries[int(candidate_index)]
            existing = self.session.prepare(entry.source_path)
            comparison = self.session.compare_prepared(
                existing,
                image,
                threshold_profile=self.threshold_profile,
            )
            confirmed_comparisons += 1
            if comparison.decision.equivalent:
                return QueueCheckResult(
                    matched=True,
                    added=False,
                    incoming_path=source_path,
                    entry=None,
                    matched_entry=entry,
                    comparison=comparison,
                    exact_hash_match=False,
                    sscd_candidates=candidate_count,
                    sscd_similarity=float(similarity),
                    confirmed_comparisons=confirmed_comparisons,
                    queue_size=len(self),
                )

        return QueueCheckResult(
            matched=False,
            added=False,
            incoming_path=source_path,
            entry=None,
            matched_entry=None,
            comparison=None,
            exact_hash_match=False,
            sscd_candidates=candidate_count,
            sscd_similarity=float(similarities[0]),
            confirmed_comparisons=confirmed_comparisons,
            queue_size=len(self),
        )

    def search(
        self,
        source: str | Path,
    ) -> QueueCheckResult:
        self._ensure_open()
        image = self.session.prepare(source)
        source_path = str(absolute_path(source))
        exact = self._exact_match(image, source_path)
        if exact is not None:
            return exact
        if self.threshold_profile == "exact":
            return QueueCheckResult(
                matched=False,
                added=False,
                incoming_path=source_path,
                entry=None,
                matched_entry=None,
                comparison=None,
                exact_hash_match=False,
                sscd_candidates=0,
                sscd_similarity=None,
                confirmed_comparisons=0,
                queue_size=len(self),
            )
        descriptor = self.sscd_encoder.encode(image.image)
        return self._search_descriptor(
            image,
            source_path,
            descriptor,
        )

    def check_and_add(
        self,
        source: str | Path,
        *,
        item_id: str | None = None,
    ) -> QueueCheckResult:
        self._ensure_open()
        image = self.session.prepare(source)
        source_path = str(absolute_path(source))
        exact = self._exact_match(image, source_path)
        if exact is not None:
            return exact

        descriptor = (
            None
            if self.threshold_profile == "exact"
            else self.sscd_encoder.encode(image.image)
        )
        if descriptor is None:
            entry = self._make_entry(image, source, item_id)
            self._append_entry(entry, None)
            return QueueCheckResult(
                matched=False,
                added=True,
                incoming_path=source_path,
                entry=entry,
                matched_entry=None,
                comparison=None,
                exact_hash_match=False,
                sscd_candidates=0,
                sscd_similarity=None,
                confirmed_comparisons=0,
                queue_size=len(self),
            )
        result = self._search_descriptor(
            image,
            source_path,
            descriptor,
        )
        if result.matched:
            return result

        entry = self._make_entry(image, source, item_id)
        self._append_entry(entry, descriptor)
        result.added = True
        result.entry = entry
        result.queue_size = len(self)
        return result

    def descriptor_for(
        self,
        item_id: str,
    ) -> np.ndarray:
        try:
            index = self._item_ids[item_id]
        except KeyError as exc:
            raise KeyError(f"队列 item_id 不存在：{item_id}") from exc
        return self._descriptors[index].copy()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_encoder:
            self.sscd_encoder.close()
        if self._owns_session:
            self.session.close()

    def __enter__(self) -> PhotoQueueIndex:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()
