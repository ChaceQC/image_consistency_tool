from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


FINGERPRINT_SCHEMA = "image-consistency-fingerprint-v1"
FINGERPRINT_GRID_SIZE = 16
FINGERPRINT_WORD_COUNT = (
    FINGERPRINT_GRID_SIZE * FINGERPRINT_GRID_SIZE // 64
)
DCT_INPUT_SIZE = 32


def _build_dct_matrix(size: int) -> np.ndarray:
    positions = np.arange(size, dtype=np.float32) + 0.5
    frequencies = np.arange(size, dtype=np.float32)[:, None]
    matrix = np.cos(
        np.pi / size * frequencies * positions
    ).astype(np.float32)
    matrix[0] *= np.sqrt(1.0 / size)
    matrix[1:] *= np.sqrt(2.0 / size)
    return matrix


_DCT_MATRIX = _build_dct_matrix(DCT_INPUT_SIZE)


@dataclass(frozen=True)
class PhotoFingerprint:
    perceptual_hash: tuple[int, ...]
    difference_hash: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.perceptual_hash) != FINGERPRINT_WORD_COUNT:
            raise ValueError("perceptual_hash 长度不正确")
        if len(self.difference_hash) != FINGERPRINT_WORD_COUNT:
            raise ValueError("difference_hash 长度不正确")

    def perceptual_array(self) -> np.ndarray:
        return np.asarray(self.perceptual_hash, dtype=np.uint64)

    def difference_array(self) -> np.ndarray:
        return np.asarray(self.difference_hash, dtype=np.uint64)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": FINGERPRINT_SCHEMA,
            "perceptual_hash": [
                f"{word:016x}" for word in self.perceptual_hash
            ],
            "difference_hash": [
                f"{word:016x}" for word in self.difference_hash
            ],
        }


def _pack_bits(bits: np.ndarray) -> tuple[int, ...]:
    flattened = np.asarray(bits, dtype=np.uint8).reshape(-1)
    expected_bits = FINGERPRINT_WORD_COUNT * 64
    if flattened.size != expected_bits:
        raise ValueError(
            f"指纹位数应为 {expected_bits}，实际为 {flattened.size}"
        )
    packed = np.packbits(flattened, bitorder="little")
    words = np.frombuffer(packed.tobytes(), dtype="<u8")
    return tuple(int(word) for word in words)


def fingerprint_image(image: Image.Image) -> PhotoFingerprint:
    gray_for_dct = np.asarray(
        image.convert("L").resize(
            (DCT_INPUT_SIZE, DCT_INPUT_SIZE),
            Image.Resampling.LANCZOS,
        ),
        dtype=np.float32,
    )
    coefficients = (
        _DCT_MATRIX @ gray_for_dct @ _DCT_MATRIX.T
    )
    low_frequency = coefficients[
        :FINGERPRINT_GRID_SIZE,
        :FINGERPRINT_GRID_SIZE,
    ].reshape(-1)
    threshold = float(np.median(low_frequency[1:]))
    perceptual_bits = low_frequency >= threshold

    difference_width = FINGERPRINT_GRID_SIZE + 1
    gray_for_difference = np.asarray(
        image.convert("L").resize(
            (difference_width, FINGERPRINT_GRID_SIZE),
            Image.Resampling.LANCZOS,
        ),
        dtype=np.int16,
    )
    difference_bits = (
        gray_for_difference[:, 1:]
        >= gray_for_difference[:, :-1]
    )
    return PhotoFingerprint(
        perceptual_hash=_pack_bits(perceptual_bits),
        difference_hash=_pack_bits(difference_bits),
    )
