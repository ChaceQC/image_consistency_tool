from __future__ import annotations

import hashlib
import warnings
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from .errors import (
    AnimationPolicyError,
    ImageDecodeError,
    ImageLimitError,
)
from .types import (
    CanonicalImage,
    CanonicalizationConfig,
    ImageMetadata,
    absolute_path,
)


ORIENTATION_TAG = 274
HASH_CHUNK_SIZE = 1024 * 1024
CANONICAL_HASH_STRIP_HEIGHT = 256


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_canonical_image(image: Image.Image) -> str:
    digest = hashlib.sha256()
    digest.update(b"image-consistency-canonical-rgb-v1\0")
    digest.update(image.width.to_bytes(8, "big"))
    digest.update(image.height.to_bytes(8, "big"))
    for top in range(0, image.height, CANONICAL_HASH_STRIP_HEIGHT):
        bottom = min(top + CANONICAL_HASH_STRIP_HEIGHT, image.height)
        digest.update(image.crop((0, top, image.width, bottom)).tobytes())
    return digest.hexdigest()


def _select_frame(
    opened: Image.Image,
    config: CanonicalizationConfig,
) -> tuple[Image.Image, int, int, bool]:
    frame_count = int(getattr(opened, "n_frames", 1))
    animated = frame_count > 1

    if animated and config.frame_policy == "reject":
        raise AnimationPolicyError(
            f"图片包含 {frame_count} 帧；默认策略拒绝隐式比较动画或多页图片。"
            "请明确使用 frame_policy=first 或 frame_policy=index。"
        )

    if config.frame_policy == "index":
        selected_frame = config.frame_index
    else:
        selected_frame = 0

    if selected_frame >= frame_count:
        raise AnimationPolicyError(
            f"请求第 {selected_frame} 帧，但图片只有 {frame_count} 帧"
        )

    opened.seek(selected_frame)
    opened.load()
    return opened.copy(), frame_count, selected_frame, animated


def _extract_alpha(image: Image.Image) -> tuple[Image.Image | None, bool]:
    had_alpha = "A" in image.getbands() or "transparency" in image.info
    if not had_alpha:
        return None, False
    return image.convert("RGBA").getchannel("A"), True


def _convert_color_to_srgb(
    image: Image.Image,
    icc_profile: bytes | None,
    invalid_icc_policy: str,
    result_warnings: list[str],
) -> tuple[Image.Image, bool]:
    converted = False

    if icc_profile:
        try:
            source_profile = ImageCms.ImageCmsProfile(BytesIO(icc_profile))
            target_profile = ImageCms.createProfile("sRGB")
            source_image = image
            if source_image.mode not in {"RGB", "CMYK", "LAB", "L"}:
                source_image = source_image.convert("RGB")
            converted_image = ImageCms.profileToProfile(
                source_image,
                source_profile,
                target_profile,
                outputMode="RGB",
            )
            converted = True
            return converted_image, converted
        except (OSError, ValueError, ImageCms.PyCMSError) as exc:
            if invalid_icc_policy == "reject":
                raise ImageDecodeError(f"ICC 色彩配置转换失败：{exc}") from exc
            result_warnings.append(
                f"嵌入 ICC 配置无法使用，已回退到 Pillow 默认颜色转换：{exc}"
            )

    if image.mode == "LAB":
        try:
            source_profile = ImageCms.createProfile("LAB")
            target_profile = ImageCms.createProfile("sRGB")
            return (
                ImageCms.profileToProfile(
                    image,
                    source_profile,
                    target_profile,
                    outputMode="RGB",
                ),
                True,
            )
        except (OSError, ValueError, ImageCms.PyCMSError) as exc:
            raise ImageDecodeError(f"无 ICC 的 LAB 图片转换失败：{exc}") from exc

    return image.convert("RGB"), converted


def _composite_alpha(
    rgb: Image.Image,
    alpha: Image.Image | None,
    background_rgb: tuple[int, int, int],
) -> Image.Image:
    if alpha is None:
        return rgb
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.LANCZOS)
    background = Image.new("RGB", rgb.size, background_rgb)
    return Image.composite(rgb, background, alpha)


def load_canonical_image(
    source: str | Path,
    config: CanonicalizationConfig,
) -> CanonicalImage:
    """
    Decode a source file into a deterministic RGB/sRGB visual canvas.

    File metadata is intentionally excluded from the canonical hash. EXIF
    orientation, embedded ICC color conversion, palette transparency and alpha
    compositing are applied before comparison.
    """

    config.validate()
    path = absolute_path(source)
    if not path.exists():
        raise ImageDecodeError(f"图片不存在：{path}")
    if not path.is_file():
        raise ImageDecodeError(f"路径不是普通文件：{path}")

    result_warnings: list[str] = []
    source_sha256 = _hash_file(path)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as opened:
                source_format = opened.format or "UNKNOWN"
                source_mode = opened.mode
                source_size = opened.size
                source_pixels = opened.width * opened.height
                if source_pixels > config.max_pixels:
                    raise ImageLimitError(
                        f"图片尺寸 {opened.width}x{opened.height}="
                        f"{source_pixels:,} 像素，超过限制 {config.max_pixels:,}"
                    )

                embedded_icc_bytes = opened.info.get("icc_profile")
                frame, frame_count, selected_frame, animated = _select_frame(
                    opened,
                    config,
                )

        exif_orientation = frame.getexif().get(ORIENTATION_TAG)
        exif_transposed = exif_orientation not in (None, 1)
        frame = ImageOps.exif_transpose(frame)
        alpha, had_alpha = _extract_alpha(frame)
        rgb, icc_converted = _convert_color_to_srgb(
            frame,
            embedded_icc_bytes,
            config.invalid_icc_policy,
            result_warnings,
        )
        canonical = _composite_alpha(rgb, alpha, config.background_rgb)

    except ImageLimitError:
        raise
    except AnimationPolicyError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageDecodeError(f"图片解码失败：{path}：{exc}") from exc
    except Image.DecompressionBombError as exc:
        raise ImageLimitError(f"图片触发 Pillow 解压缩炸弹保护：{path}") from exc
    except Image.DecompressionBombWarning as exc:
        raise ImageLimitError(f"图片尺寸触发 Pillow 安全警告：{path}") from exc

    canonical_pixels = canonical.width * canonical.height
    if canonical_pixels > config.max_pixels:
        raise ImageLimitError(
            f"方向修正后的图片为 {canonical.width}x{canonical.height}，"
            f"超过限制 {config.max_pixels:,} 像素"
        )

    metadata = ImageMetadata(
        source_path=str(path),
        source_sha256=source_sha256,
        source_format=source_format,
        source_mode=source_mode,
        source_size=source_size,
        canonical_size=canonical.size,
        canonical_sha256=_hash_canonical_image(canonical),
        frame_count=frame_count,
        selected_frame=selected_frame,
        animated=animated,
        had_alpha=had_alpha,
        exif_orientation=exif_orientation,
        exif_transposed=exif_transposed,
        embedded_icc=embedded_icc_bytes is not None,
        icc_converted_to_srgb=icc_converted,
        warnings=result_warnings,
    )
    return CanonicalImage(image=canonical, metadata=metadata)

