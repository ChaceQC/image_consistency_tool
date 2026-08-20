from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .fingerprint import (
    FINGERPRINT_WORD_COUNT,
    PhotoFingerprint,
    fingerprint_image,
)
from .session import ComparisonSession
from .types import (
    CanonicalImage,
    CanonicalizationConfig,
    ComparisonResult,
    FeatureConfig,
    absolute_path,
)


DEFAULT_PERCEPTUAL_HASH_DISTANCE = 24
DEFAULT_DIFFERENCE_HASH_DISTANCE = 32
DEFAULT_INDEX_CAPACITY = 64


@dataclass(frozen=True)
class QueueEntry:
    item_id: str
    source_path: str
    canonical_sha256: str
    canonical_size: tuple[int, int]
    fingerprint: PhotoFingerprint

    def to_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "source_path": self.source_path,
            "canonical_sha256": self.canonical_sha256,
            "canonical_size": list(self.canonical_size),
            "fingerprint": self.fingerprint.to_dict(),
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
    fingerprint_candidates: int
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
            "fingerprint_candidates": self.fingerprint_candidates,
            "confirmed_comparisons": self.confirmed_comparisons,
            "queue_size": self.queue_size,
        }


class PhotoQueueIndex:
    """
    Incremental photo queue with fingerprint candidate retrieval.

    Each image is decoded and fingerprinted once when it arrives. Searching a
    growing queue performs a vectorized scan over compact hashes, then runs the
    full image comparison only for fingerprint candidates.
    """

    def __init__(
        self,
        *,
        canonicalization: CanonicalizationConfig | None = None,
        feature_config: FeatureConfig | None = None,
        threshold_profile: str = "photographic",
        perceptual_hash_distance: int = (
            DEFAULT_PERCEPTUAL_HASH_DISTANCE
        ),
        difference_hash_distance: int = (
            DEFAULT_DIFFERENCE_HASH_DISTANCE
        ),
        session: ComparisonSession | None = None,
        initial_capacity: int = DEFAULT_INDEX_CAPACITY,
    ) -> None:
        if not 0 <= perceptual_hash_distance <= 256:
            raise ValueError(
                "perceptual_hash_distance 必须在 0..256 范围内"
            )
        if not 0 <= difference_hash_distance <= 256:
            raise ValueError(
                "difference_hash_distance 必须在 0..256 范围内"
            )
        if initial_capacity < 1:
            raise ValueError("initial_capacity 必须大于 0")

        self.threshold_profile = threshold_profile
        self.perceptual_hash_distance = perceptual_hash_distance
        self.difference_hash_distance = difference_hash_distance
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
        if canonicalization is not None and session is not None:
            raise ValueError(
                "传入 session 时不要同时传 canonicalization"
            )
        if feature_config is not None and session is not None:
            raise ValueError(
                "传入 session 时不要同时传 feature_config"
            )

        self._entries: list[QueueEntry] = []
        self._item_ids: dict[str, int] = {}
        self._canonical_hashes: dict[str, list[int]] = {}
        self._capacity = initial_capacity
        self._perceptual_hashes = np.empty(
            (self._capacity, FINGERPRINT_WORD_COUNT),
            dtype=np.uint64,
        )
        self._difference_hashes = np.empty(
            (self._capacity, FINGERPRINT_WORD_COUNT),
            dtype=np.uint64,
        )
        self._widths = np.empty(self._capacity, dtype=np.int32)
        self._heights = np.empty(self._capacity, dtype=np.int32)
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

        perceptual = np.empty(
            (new_capacity, FINGERPRINT_WORD_COUNT),
            dtype=np.uint64,
        )
        difference = np.empty(
            (new_capacity, FINGERPRINT_WORD_COUNT),
            dtype=np.uint64,
        )
        widths = np.empty(new_capacity, dtype=np.int32)
        heights = np.empty(new_capacity, dtype=np.int32)
        current = len(self._entries)
        perceptual[:current] = self._perceptual_hashes[:current]
        difference[:current] = self._difference_hashes[:current]
        widths[:current] = self._widths[:current]
        heights[:current] = self._heights[:current]
        self._perceptual_hashes = perceptual
        self._difference_hashes = difference
        self._widths = widths
        self._heights = heights
        self._capacity = new_capacity

    def _make_entry(
        self,
        image: CanonicalImage,
        source: str | Path,
        item_id: str | None,
        fingerprint: PhotoFingerprint,
    ) -> QueueEntry:
        source_path = str(absolute_path(source))
        resolved_item_id = item_id or source_path
        return QueueEntry(
            item_id=resolved_item_id,
            source_path=source_path,
            canonical_sha256=image.metadata.canonical_sha256,
            canonical_size=image.metadata.canonical_size,
            fingerprint=fingerprint,
        )

    def _append_entry(self, entry: QueueEntry) -> QueueEntry:
        if entry.item_id in self._item_ids:
            raise ValueError(f"队列 item_id 已存在：{entry.item_id}")
        index = len(self._entries)
        self._ensure_capacity(index + 1)
        self._perceptual_hashes[index] = (
            entry.fingerprint.perceptual_array()
        )
        self._difference_hashes[index] = (
            entry.fingerprint.difference_array()
        )
        self._widths[index] = entry.canonical_size[0]
        self._heights[index] = entry.canonical_size[1]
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
        fingerprint = fingerprint_image(image.image)
        entry = self._make_entry(
            image,
            source,
            item_id,
            fingerprint,
        )
        return self._append_entry(entry)

    def add_many(
        self,
        sources: Iterable[str | Path],
    ) -> list[QueueEntry]:
        return [self.add(source) for source in sources]

    def _candidate_indices(
        self,
        image: CanonicalImage,
        fingerprint: PhotoFingerprint,
    ) -> np.ndarray:
        count = len(self._entries)
        if count == 0:
            return np.empty(0, dtype=np.int64)

        perceptual_query = fingerprint.perceptual_array()
        difference_query = fingerprint.difference_array()
        perceptual_distance = np.bitwise_count(
            self._perceptual_hashes[:count] ^ perceptual_query
        ).sum(axis=1, dtype=np.uint16)
        difference_distance = np.bitwise_count(
            self._difference_hashes[:count] ^ difference_query
        ).sum(axis=1, dtype=np.uint16)
        mask = (
            perceptual_distance <= self.perceptual_hash_distance
        ) & (
            difference_distance <= self.difference_hash_distance
        )

        if self.session.feature_config.size_policy == "strict":
            width, height = image.metadata.canonical_size
            mask &= self._widths[:count] == width
            mask &= self._heights[:count] == height

        candidates = np.flatnonzero(mask)
        if candidates.size < 2:
            return candidates
        score = (
            perceptual_distance[candidates].astype(np.uint16) * 2
            + difference_distance[candidates]
        )
        return candidates[np.argsort(score, kind="stable")]

    def _search_prepared(
        self,
        image: CanonicalImage,
        source: str | Path,
        fingerprint: PhotoFingerprint,
    ) -> QueueCheckResult:
        source_path = str(absolute_path(source))
        exact_indices = self._canonical_hashes.get(
            image.metadata.canonical_sha256,
            [],
        )
        if exact_indices:
            matched_entry = self._entries[exact_indices[0]]
            return QueueCheckResult(
                matched=True,
                added=False,
                incoming_path=source_path,
                entry=None,
                matched_entry=matched_entry,
                comparison=None,
                exact_hash_match=True,
                fingerprint_candidates=0,
                confirmed_comparisons=0,
                queue_size=len(self),
            )

        if self.threshold_profile == "exact":
            return QueueCheckResult(
                matched=False,
                added=False,
                incoming_path=source_path,
                entry=None,
                matched_entry=None,
                comparison=None,
                exact_hash_match=False,
                fingerprint_candidates=0,
                confirmed_comparisons=0,
                queue_size=len(self),
            )

        candidates = self._candidate_indices(image, fingerprint)
        confirmed_comparisons = 0
        for candidate_index in candidates:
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
                    fingerprint_candidates=int(candidates.size),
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
            fingerprint_candidates=int(candidates.size),
            confirmed_comparisons=confirmed_comparisons,
            queue_size=len(self),
        )

    def search(
        self,
        source: str | Path,
    ) -> QueueCheckResult:
        self._ensure_open()
        image = self.session.prepare(source)
        fingerprint = fingerprint_image(image.image)
        return self._search_prepared(
            image,
            source,
            fingerprint,
        )

    def check_and_add(
        self,
        source: str | Path,
        *,
        item_id: str | None = None,
    ) -> QueueCheckResult:
        self._ensure_open()
        image = self.session.prepare(source)
        fingerprint = fingerprint_image(image.image)
        result = self._search_prepared(
            image,
            source,
            fingerprint,
        )
        if result.matched:
            return result

        entry = self._make_entry(
            image,
            source,
            item_id,
            fingerprint,
        )
        self._append_entry(entry)
        result.added = True
        result.entry = entry
        result.queue_size = len(self)
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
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
