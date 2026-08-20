from __future__ import annotations

import hashlib
import os
import tempfile
from itertools import islice
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from .errors import SSCDDependencyError, SSCDModelError


SSCD_DESCRIPTOR_SCHEMA = "sscd-disc-mixup-512-v1"
SSCD_DESCRIPTOR_DIMENSION = 512
SSCD_INPUT_SIZE = 320
SSCD_MODEL_FILENAME = "sscd_disc_mixup.torchscript.pt"
SSCD_MODEL_URL = (
    "https://dl.fbaipublicfiles.com/sscd-copy-detection/"
    "sscd_disc_mixup.torchscript.pt"
)
SSCD_MODEL_SHA256 = (
    "9f26bd4c848cc19b73d2ae92eea6e048"
    "86f61a7b764ceb7a13aeee62e6a6db56"
)
IMAGENET_MEAN = np.asarray(
    (0.485, 0.456, 0.406),
    dtype=np.float32,
).reshape(1, 1, 3)
IMAGENET_STD = np.asarray(
    (0.229, 0.224, 0.225),
    dtype=np.float32,
).reshape(1, 1, 3)


@runtime_checkable
class DescriptorEncoder(Protocol):
    @property
    def descriptor_schema(self) -> str:
        ...

    @property
    def dimension(self) -> int:
        ...

    @property
    def batch_size(self) -> int:
        ...

    def encode(self, image: Image.Image) -> np.ndarray:
        ...

    def encode_many(
        self,
        images: Iterable[Image.Image],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        ...

    def close(self) -> None:
        ...


def _default_cache_dir() -> Path:
    override = os.environ.get("IMAGE_CONSISTENCY_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve() / "models"
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return (
                Path(local_app_data)
                / "image_consistency"
                / "models"
            ).resolve()
    return (
        Path.home()
        / ".cache"
        / "image_consistency"
        / "models"
    ).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class SSCDEncoder:
    """
    Lazy TorchScript encoder for Meta's ``sscd_disc_mixup`` model.

    PyTorch and the model are loaded on the first encode call. The default
    model is downloaded into a user cache and verified with SHA-256.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        model_url: str = SSCD_MODEL_URL,
        model_sha256: str | None = None,
        device: str | None = None,
        input_size: int = SSCD_INPUT_SIZE,
        batch_size: int = 16,
        auto_download: bool = True,
    ) -> None:
        if input_size < 32:
            raise ValueError("input_size 不能小于 32")
        if batch_size < 1:
            raise ValueError("batch_size 必须大于 0")

        self._explicit_model_path = model_path is not None
        if model_path is not None:
            self.model_path = Path(model_path).expanduser().resolve()
        else:
            root = (
                Path(cache_dir).expanduser().resolve()
                if cache_dir is not None
                else _default_cache_dir()
            )
            self.model_path = root / SSCD_MODEL_FILENAME

        self.model_url = model_url
        self.model_sha256 = (
            model_sha256
            if model_sha256 is not None
            else (
                SSCD_MODEL_SHA256
                if not self._explicit_model_path
                and model_url == SSCD_MODEL_URL
                else None
            )
        )
        self.requested_device = device
        self.input_size = input_size
        self.batch_size = batch_size
        self.auto_download = auto_download

        self._torch: Any | None = None
        self._model: Any | None = None
        self._device: Any | None = None
        self._load_lock = RLock()
        self._inference_lock = RLock()
        self._closed = False

    @property
    def descriptor_schema(self) -> str:
        return SSCD_DESCRIPTOR_SCHEMA

    @property
    def dimension(self) -> int:
        return SSCD_DESCRIPTOR_DIMENSION

    @property
    def device(self) -> str | None:
        if self._device is None:
            return self.requested_device
        return str(self._device)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SSCDEncoder 已关闭")

    def _ensure_model_file(self) -> Path:
        path = self.model_path
        if path.is_file():
            self._verify_model_file(path)
            return path
        if self._explicit_model_path or not self.auto_download:
            raise SSCDModelError(f"SSCD 模型不存在：{path}")

        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".download",
            dir=path.parent,
        )
        temporary = Path(temporary_name)
        digest = hashlib.sha256()
        try:
            request = Request(
                self.model_url,
                headers={
                    "User-Agent": "image-consistency/1.4",
                },
            )
            with os.fdopen(descriptor, "wb") as output:
                try:
                    with urlopen(request, timeout=60) as response:
                        while chunk := response.read(1024 * 1024):
                            output.write(chunk)
                            digest.update(chunk)
                except (HTTPError, URLError, TimeoutError) as exc:
                    raise SSCDModelError(
                        f"下载 SSCD 模型失败：{exc}"
                    ) from exc
                output.flush()
                os.fsync(output.fileno())

            actual = digest.hexdigest()
            if (
                self.model_sha256 is not None
                and actual.lower() != self.model_sha256.lower()
            ):
                raise SSCDModelError(
                    "下载的 SSCD 模型 SHA-256 不匹配："
                    f"expected={self.model_sha256} actual={actual}"
                )
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return path

    def _verify_model_file(self, path: Path) -> None:
        if self.model_sha256 is None:
            return
        actual = _sha256(path)
        if actual.lower() != self.model_sha256.lower():
            raise SSCDModelError(
                "SSCD 模型 SHA-256 不匹配："
                f"expected={self.model_sha256} actual={actual} "
                f"path={path}"
            )

    def _load_model(self) -> tuple[Any, Any, Any]:
        self._ensure_open()
        with self._load_lock:
            if self._model is not None:
                return self._torch, self._model, self._device
            try:
                import torch
            except ModuleNotFoundError as exc:
                raise SSCDDependencyError(
                    "SSCD 推理需要 PyTorch；请安装 "
                    "image-consistency[sscd]"
                ) from exc

            model_path = self._ensure_model_file()
            requested = self.requested_device
            if requested is None:
                requested = (
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
            try:
                device = torch.device(requested)
                with model_path.open("rb") as model_file:
                    model = torch.jit.load(
                        model_file,
                        map_location=device,
                    )
                model.eval()
                model.to(device)
            except (OSError, RuntimeError, ValueError) as exc:
                raise SSCDModelError(
                    f"加载 SSCD TorchScript 模型失败：{exc}"
                ) from exc

            self._torch = torch
            self._model = model
            self._device = device
            return torch, model, device

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        resized = image.convert("RGB").resize(
            (self.input_size, self.input_size),
            Image.Resampling.BILINEAR,
        )
        array = np.asarray(resized, dtype=np.float32) / 255.0
        normalized = (array - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(
            normalized.transpose(2, 0, 1),
            dtype=np.float32,
        )

    def encode(self, image: Image.Image) -> np.ndarray:
        descriptors = self.encode_many((image,), batch_size=1)
        return descriptors[0]

    def encode_many(
        self,
        images: Iterable[Image.Image],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self._ensure_open()
        effective_batch_size = (
            self.batch_size if batch_size is None else batch_size
        )
        if effective_batch_size < 1:
            raise ValueError("batch_size 必须大于 0")

        iterator = iter(images)
        output_batches: list[np.ndarray] = []
        while True:
            image_batch = list(
                islice(iterator, effective_batch_size)
            )
            if not image_batch:
                break
            prepared = [
                self._preprocess(image)
                for image in image_batch
            ]
            torch, model, device = self._load_model()
            with self._inference_lock, torch.inference_mode():
                batch_array = np.stack(
                    prepared,
                    axis=0,
                )
                batch = torch.from_numpy(batch_array).to(device)
                output = model(batch)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                if output.ndim != 2 or output.shape[1] != self.dimension:
                    raise SSCDModelError(
                        "SSCD 模型输出维度异常："
                        f"{tuple(output.shape)}"
                    )
                output = torch.nn.functional.normalize(
                    output.float(),
                    p=2,
                    dim=1,
                )
                output_batches.append(
                    output.cpu().numpy().astype(
                        np.float32,
                        copy=False,
                    )
                )
        if not output_batches:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )
        return np.concatenate(output_batches, axis=0)

    def model_info(self) -> dict[str, object]:
        return {
            "descriptor_schema": SSCD_DESCRIPTOR_SCHEMA,
            "dimension": self.dimension,
            "input_size": self.input_size,
            "model_path": str(self.model_path),
            "model_url": self.model_url,
            "model_sha256": self.model_sha256,
            "device": self.device,
            "loaded": self._model is not None,
        }

    def close(self) -> None:
        with self._load_lock:
            if self._closed:
                return
            self._closed = True
            torch = self._torch
            device = self._device
            self._model = None
            self._device = None
            self._torch = None
        if (
            torch is not None
            and device is not None
            and getattr(device, "type", None) == "cuda"
        ):
            torch.cuda.empty_cache()

    def __enter__(self) -> SSCDEncoder:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()
