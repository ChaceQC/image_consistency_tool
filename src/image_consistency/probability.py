from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .errors import ModelValidationError
from .image_io import load_canonical_image
from .json_io import atomic_write_json, read_json
from .metrics import FEATURE_SCHEMA, extract_features, feature_vector
from .types import CanonicalizationConfig, FeatureConfig


MODEL_SCHEMA = "image-consistency-probability-model-v1"
CalibrationMethod = Literal["sigmoid", "isotonic"]

MODEL_FEATURE_NAMES = [
    "canonical_exact",
    "exact_pixel_ratio",
    "mae",
    "rmse",
    "channel_diff_p95",
    "channel_diff_p99",
    "max_channel_diff",
    "pixel_diff_ratio_gt_1",
    "pixel_diff_ratio_gt_2",
    "pixel_diff_ratio_gt_4",
    "pixel_diff_ratio_gt_8",
    "pixel_diff_ratio_gt_12",
    "ssim_gray",
    "ssim_color",
    "luminance_ncc",
    "delta_e_mean",
    "delta_e_p95",
    "delta_e_p99",
    "delta_e_ratio_gt_jnd",
    "edge_mae",
    "largest_changed_region_ratio",
    "changed_bbox_ratio",
    "low_frequency_ssim",
    "low_frequency_ncc",
    "low_frequency_mae",
    "low_frequency_block_mae_p95",
    "low_frequency_block_mae_p99",
    "low_frequency_block_mae_max",
    "second_image_resized",
]


@dataclass(frozen=True)
class PairRecord:
    image_a: Path
    image_b: Path
    label: int
    split: str | None
    group_id: str | None
    row_number: int


@dataclass
class ProbabilityModel:
    payload: dict[str, Any]

    @property
    def canonicalization(self) -> CanonicalizationConfig:
        return CanonicalizationConfig.from_dict(
            self.payload["canonicalization"]
        )

    @property
    def feature_config(self) -> FeatureConfig:
        return FeatureConfig.from_dict(self.payload["feature_config"])

    @property
    def threshold(self) -> float:
        return float(self.payload["decision_threshold"])

    @property
    def feature_names(self) -> list[str]:
        return list(self.payload["feature_names"])

    def predict_probability(self, features: dict[str, float]) -> float:
        vector = feature_vector(features, self.feature_names)
        scaler = self.payload["estimator"]["scaler"]
        mean = np.asarray(scaler["mean"], dtype=float)
        scale = np.asarray(scaler["scale"], dtype=float)
        coefficients = np.asarray(
            self.payload["estimator"]["classifier"]["coefficients"],
            dtype=float,
        )
        intercept = float(
            self.payload["estimator"]["classifier"]["intercept"]
        )

        standardized = (vector - mean) / scale
        score = float(np.dot(standardized, coefficients) + intercept)
        calibrator = self.payload["estimator"]["calibrator"]

        if calibrator["method"] == "sigmoid":
            calibrated_score = (
                float(calibrator["coefficient"]) * score
                + float(calibrator["intercept"])
            )
            probability = _sigmoid(calibrated_score)
        else:
            probability = float(
                np.interp(
                    score,
                    np.asarray(calibrator["x_thresholds"], dtype=float),
                    np.asarray(calibrator["y_thresholds"], dtype=float),
                )
            )
        return min(1.0, max(0.0, probability))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_label(raw: str, row_number: int) -> int:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "same", "equivalent", "一致"}:
        return 1
    if normalized in {"0", "false", "different", "不一致"}:
        return 0
    raise ModelValidationError(
        f"清单第 {row_number} 行 label={raw!r}；只接受 0/1、same/different"
    )


def load_manifest(path: str | Path) -> list[PairRecord]:
    manifest = Path(path).expanduser().resolve()
    if not manifest.is_file():
        raise ModelValidationError(f"训练清单不存在：{manifest}")

    records: list[PairRecord] = []
    seen_pairs: dict[tuple[str, str], int] = {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_a", "image_b", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ModelValidationError(
                "CSV 必须包含 image_a,image_b,label 三列；"
                "可选 split,group_id"
            )

        for row_number, row in enumerate(reader, start=2):
            raw_a = (row.get("image_a") or "").strip()
            raw_b = (row.get("image_b") or "").strip()
            if not raw_a or not raw_b:
                raise ModelValidationError(
                    f"清单第 {row_number} 行缺少 image_a 或 image_b"
                )
            image_a = (manifest.parent / raw_a).resolve()
            image_b = (manifest.parent / raw_b).resolve()
            if not image_a.is_file() or not image_b.is_file():
                raise ModelValidationError(
                    f"清单第 {row_number} 行图片不存在："
                    f"{image_a} / {image_b}"
                )

            pair_key = tuple(sorted((str(image_a), str(image_b))))
            if pair_key in seen_pairs:
                raise ModelValidationError(
                    f"清单第 {row_number} 行与第 {seen_pairs[pair_key]} 行"
                    "重复使用同一图片对"
                )
            seen_pairs[pair_key] = row_number

            raw_split = (row.get("split") or "").strip().lower()
            split = raw_split or None
            if split not in {None, "train", "calibration", "test"}:
                raise ModelValidationError(
                    f"清单第 {row_number} 行 split={raw_split!r}；"
                    "只接受 train/calibration/test"
                )
            group_id = (row.get("group_id") or "").strip() or None
            records.append(
                PairRecord(
                    image_a=image_a,
                    image_b=image_b,
                    label=_parse_label(row["label"], row_number),
                    split=split,
                    group_id=group_id,
                    row_number=row_number,
                )
            )

    if len(records) < 30:
        raise ModelValidationError(
            "训练清单至少需要 30 对图片；生产使用建议每类数百对以上"
        )
    labels = np.asarray([record.label for record in records])
    counts = np.bincount(labels, minlength=2)
    if min(counts) < 10:
        raise ModelValidationError(
            "每个类别至少需要 10 对图片；"
            f"当前不一致={counts[0]}，一致={counts[1]}"
        )
    return records


def _validate_split_classes(
    records: list[PairRecord],
    indices_by_split: dict[str, np.ndarray],
) -> None:
    for split_name, indices in indices_by_split.items():
        labels = {records[int(index)].label for index in indices}
        if labels != {0, 1}:
            raise ModelValidationError(
                f"{split_name} 划分必须同时包含一致和不一致样本"
            )


def _explicit_splits(
    records: list[PairRecord],
) -> dict[str, np.ndarray] | None:
    has_split = [record.split is not None for record in records]
    if any(has_split) and not all(has_split):
        raise ModelValidationError(
            "split 列必须全部填写，或全部留空由工具自动划分"
        )
    if not any(has_split):
        return None

    indices = {
        name: np.asarray(
            [
                index
                for index, record in enumerate(records)
                if record.split == name
            ],
            dtype=int,
        )
        for name in ("train", "calibration", "test")
    }
    if any(len(value) == 0 for value in indices.values()):
        raise ModelValidationError(
            "显式 split 必须包含 train、calibration、test 三部分"
        )

    groups: dict[str, set[str]] = {}
    for record in records:
        if record.group_id is not None:
            groups.setdefault(record.group_id, set()).add(record.split or "")
    leaked = [group for group, splits in groups.items() if len(splits) > 1]
    if leaked:
        raise ModelValidationError(
            "同一 group_id 出现在多个划分中，存在数据泄漏："
            + ", ".join(leaked[:10])
        )

    _validate_split_classes(records, indices)
    return indices


def _automatic_splits(
    records: list[PairRecord],
    seed: int,
) -> dict[str, np.ndarray]:
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    labels = np.asarray([record.label for record in records], dtype=int)
    all_indices = np.arange(len(records), dtype=int)
    group_presence = [record.group_id is not None for record in records]
    if any(group_presence) and not all(group_presence):
        raise ModelValidationError(
            "group_id 必须全部填写，或全部留空"
        )

    for attempt in range(100):
        attempt_seed = seed + attempt
        if all(group_presence):
            groups = np.asarray(
                [record.group_id for record in records],
                dtype=object,
            )
            first_split = GroupShuffleSplit(
                n_splits=1,
                test_size=0.20,
                random_state=attempt_seed,
            )
            train_cal, test = next(
                first_split.split(all_indices, labels, groups)
            )
            second_split = GroupShuffleSplit(
                n_splits=1,
                test_size=0.25,
                random_state=attempt_seed + 10_000,
            )
            train_relative, calibration_relative = next(
                second_split.split(
                    train_cal,
                    labels[train_cal],
                    groups[train_cal],
                )
            )
            train = train_cal[train_relative]
            calibration = train_cal[calibration_relative]
        else:
            train_cal, test = train_test_split(
                all_indices,
                test_size=0.20,
                random_state=attempt_seed,
                stratify=labels,
            )
            train, calibration = train_test_split(
                train_cal,
                test_size=0.25,
                random_state=attempt_seed + 10_000,
                stratify=labels[train_cal],
            )

        result = {
            "train": np.asarray(train, dtype=int),
            "calibration": np.asarray(calibration, dtype=int),
            "test": np.asarray(test, dtype=int),
        }
        try:
            _validate_split_classes(records, result)
        except ModelValidationError:
            continue
        return result

    raise ModelValidationError(
        "100 次尝试后仍无法得到各类别完整的 train/calibration/test 划分；"
        "请增加数据或显式填写 split"
    )


def _extract_dataset(
    records: list[PairRecord],
    canonicalization: CanonicalizationConfig,
    feature_config: FeatureConfig,
) -> np.ndarray:
    rows: list[np.ndarray] = []
    for current, record in enumerate(records, start=1):
        try:
            first = load_canonical_image(record.image_a, canonicalization)
            second = load_canonical_image(record.image_b, canonicalization)
            features, _ = extract_features(first, second, feature_config)
            rows.append(feature_vector(features, MODEL_FEATURE_NAMES))
        except Exception as exc:
            raise ModelValidationError(
                f"提取第 {record.row_number} 行特征失败 "
                f"({current}/{len(records)})：{exc}"
            ) from exc
    matrix = np.vstack(rows)
    if not np.isfinite(matrix).all():
        raise ModelValidationError("提取的训练特征包含 NaN 或无穷值")
    return matrix


def _select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    target_false_positive_rate: float,
) -> float:
    negatives = int(np.sum(labels == 0))
    positives = int(np.sum(labels == 1))
    candidates = np.unique(
        np.concatenate(([1.0], probabilities, [0.0]))
    )[::-1]
    best_threshold = 1.0
    best_key = (-1.0, -1.0, -1.0)

    for threshold in candidates:
        predictions = probabilities >= threshold
        false_positives = int(np.sum(predictions & (labels == 0)))
        true_positives = int(np.sum(predictions & (labels == 1)))
        predicted_positives = int(np.sum(predictions))
        fpr = false_positives / negatives
        if fpr > target_false_positive_rate:
            continue
        recall = true_positives / positives
        precision = (
            true_positives / predicted_positives
            if predicted_positives
            else 0.0
        )
        key = (recall, precision, -float(threshold))
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def _binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()
    return {
        "count": int(len(labels)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(
            log_loss(labels, probabilities, labels=[0, 1])
        ),
        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def _apply_calibrator(
    scores: np.ndarray,
    calibrator_payload: dict[str, Any],
) -> np.ndarray:
    if calibrator_payload["method"] == "sigmoid":
        calibrated = (
            float(calibrator_payload["coefficient"]) * scores
            + float(calibrator_payload["intercept"])
        )
        return np.asarray([_sigmoid(float(value)) for value in calibrated])
    return np.interp(
        scores,
        np.asarray(calibrator_payload["x_thresholds"], dtype=float),
        np.asarray(calibrator_payload["y_thresholds"], dtype=float),
    )


def train_probability_model(
    manifest_path: str | Path,
    model_output: str | Path,
    *,
    report_output: str | Path | None = None,
    canonicalization: CanonicalizationConfig | None = None,
    feature_config: FeatureConfig | None = None,
    calibration_method: CalibrationMethod = "sigmoid",
    target_false_positive_rate: float = 0.01,
    seed: int = 42,
) -> tuple[ProbabilityModel, dict[str, Any]]:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if not 0 <= target_false_positive_rate <= 1:
        raise ModelValidationError(
            "target_false_positive_rate 必须在 0..1 范围内"
        )
    canonicalization = canonicalization or CanonicalizationConfig()
    feature_config = feature_config or FeatureConfig()
    canonicalization.validate()
    feature_config.validate()
    if tuple(feature_config.pixel_tolerances) != (1, 2, 4, 8, 12):
        raise ModelValidationError(
            "概率模型 v1 要求 pixel_tolerances 固定为 1,2,4,8,12"
        )

    manifest = Path(manifest_path).expanduser().resolve()
    records = load_manifest(manifest)
    indices_by_split = _explicit_splits(records) or _automatic_splits(
        records,
        seed,
    )
    matrix = _extract_dataset(records, canonicalization, feature_config)
    labels = np.asarray([record.label for record in records], dtype=int)

    train_indices = indices_by_split["train"]
    calibration_indices = indices_by_split["calibration"]
    test_indices = indices_by_split["test"]

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(matrix[train_indices])
    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=5000,
        solver="lbfgs",
        random_state=seed,
    )
    classifier.fit(train_scaled, labels[train_indices])

    calibration_scores = classifier.decision_function(
        scaler.transform(matrix[calibration_indices])
    )
    calibration_labels = labels[calibration_indices]

    if calibration_method == "sigmoid":
        calibrator = LogisticRegression(
            C=1_000_000.0,
            max_iter=5000,
            solver="lbfgs",
            random_state=seed,
        )
        calibrator.fit(
            calibration_scores.reshape(-1, 1),
            calibration_labels,
        )
        calibrator_payload: dict[str, Any] = {
            "method": "sigmoid",
            "coefficient": float(calibrator.coef_[0, 0]),
            "intercept": float(calibrator.intercept_[0]),
        }
    elif calibration_method == "isotonic":
        if len(calibration_indices) < 100:
            raise ModelValidationError(
                "isotonic 校准至少需要 100 个 calibration 样本；"
                "小数据集请使用 sigmoid"
            )
        calibrator = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            out_of_bounds="clip",
        )
        calibrator.fit(calibration_scores, calibration_labels)
        calibrator_payload = {
            "method": "isotonic",
            "x_thresholds": calibrator.X_thresholds_.tolist(),
            "y_thresholds": calibrator.y_thresholds_.tolist(),
        }
    else:
        raise ModelValidationError(
            f"未知校准方法：{calibration_method}"
        )

    calibration_probabilities = _apply_calibrator(
        calibration_scores,
        calibrator_payload,
    )
    decision_threshold = _select_threshold(
        calibration_labels,
        calibration_probabilities,
        target_false_positive_rate,
    )

    test_scores = classifier.decision_function(
        scaler.transform(matrix[test_indices])
    )
    test_probabilities = _apply_calibrator(test_scores, calibrator_payload)

    report = {
        "schema": "image-consistency-training-report-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "manifest": str(manifest),
        "manifest_sha256": _sha256(manifest),
        "split_counts": {
            name: {
                "total": int(len(indices)),
                "different": int(
                    np.sum(labels[indices] == 0)
                ),
                "same": int(np.sum(labels[indices] == 1)),
            }
            for name, indices in indices_by_split.items()
        },
        "calibration_method": calibration_method,
        "target_false_positive_rate": target_false_positive_rate,
        "decision_threshold": decision_threshold,
        "calibration_metrics": _binary_metrics(
            calibration_labels,
            calibration_probabilities,
            decision_threshold,
        ),
        "test_metrics": _binary_metrics(
            labels[test_indices],
            test_probabilities,
            decision_threshold,
        ),
    }

    payload = {
        "schema": MODEL_SCHEMA,
        "feature_schema": FEATURE_SCHEMA,
        "feature_names": MODEL_FEATURE_NAMES,
        "canonicalization": canonicalization.to_dict(),
        "feature_config": feature_config.to_dict(),
        "decision_threshold": decision_threshold,
        "estimator": {
            "scaler": {
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
            },
            "classifier": {
                "type": "standardized-logistic-regression",
                "coefficients": classifier.coef_[0].tolist(),
                "intercept": float(classifier.intercept_[0]),
            },
            "calibrator": calibrator_payload,
        },
        "training": report,
    }
    atomic_write_json(model_output, payload)
    if report_output is not None:
        atomic_write_json(report_output, report)
    model = ProbabilityModel(payload)
    validate_probability_model(model)
    return model, report


def validate_probability_model(model: ProbabilityModel) -> None:
    payload = model.payload
    if not isinstance(payload, dict):
        raise ModelValidationError("模型 JSON 根节点必须是对象")
    if payload.get("schema") != MODEL_SCHEMA:
        raise ModelValidationError(
            f"模型 schema 不受支持：{payload.get('schema')!r}"
        )
    if payload.get("feature_schema") != FEATURE_SCHEMA:
        raise ModelValidationError(
            "模型特征版本与当前程序不兼容"
        )
    feature_names = payload.get("feature_names")
    if feature_names != MODEL_FEATURE_NAMES:
        raise ModelValidationError(
            "模型特征列表与当前程序不一致"
        )

    estimator = payload.get("estimator")
    if not isinstance(estimator, dict):
        raise ModelValidationError("模型缺少 estimator 对象")
    expected = len(feature_names)
    scaler = estimator.get("scaler")
    classifier = estimator.get("classifier")
    calibrator = estimator.get("calibrator")
    if not isinstance(scaler, dict):
        raise ModelValidationError("模型缺少 estimator.scaler 对象")
    if not isinstance(classifier, dict):
        raise ModelValidationError("模型缺少 estimator.classifier 对象")
    if not isinstance(calibrator, dict):
        raise ModelValidationError("模型缺少 estimator.calibrator 对象")
    if classifier.get("type") != "standardized-logistic-regression":
        raise ModelValidationError("模型分类器类型不受支持")

    arrays = {
        "scaler.mean": scaler.get("mean"),
        "scaler.scale": scaler.get("scale"),
        "classifier.coefficients": classifier.get("coefficients"),
    }
    for name, values in arrays.items():
        if not isinstance(values, list) or len(values) != expected:
            raise ModelValidationError(
                f"模型字段 {name} 长度不正确"
            )
        if not all(math.isfinite(float(value)) for value in values):
            raise ModelValidationError(
                f"模型字段 {name} 包含非法数值"
            )
    if any(float(value) <= 0 for value in scaler["scale"]):
        raise ModelValidationError("模型 scaler.scale 必须全部大于 0")

    try:
        classifier_intercept = float(classifier["intercept"])
        threshold = model.threshold
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelValidationError(
            "模型 intercept 或 decision_threshold 缺失/非法"
        ) from exc
    if not math.isfinite(classifier_intercept):
        raise ModelValidationError("模型 classifier.intercept 非法")
    if not 0 <= threshold <= 1:
        raise ModelValidationError("模型 decision_threshold 必须在 0..1")
    try:
        model.canonicalization.validate()
        model.feature_config.validate()
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelValidationError(
            f"模型预处理配置非法：{exc}"
        ) from exc

    method = calibrator.get("method")
    if method == "sigmoid":
        for name in ("coefficient", "intercept"):
            try:
                value = float(calibrator[name])
            except (KeyError, TypeError, ValueError) as exc:
                raise ModelValidationError(
                    f"模型 calibrator.{name} 缺失/非法"
                ) from exc
            if not math.isfinite(value):
                raise ModelValidationError(
                    f"模型 calibrator.{name} 非法"
                )
    elif method == "isotonic":
        x_values = calibrator.get("x_thresholds", [])
        y_values = calibrator.get("y_thresholds", [])
        if (
            len(x_values) < 2
            or len(x_values) != len(y_values)
            or any(
                float(left) >= float(right)
                for left, right in zip(x_values, x_values[1:])
            )
            or any(not 0 <= float(value) <= 1 for value in y_values)
        ):
            raise ModelValidationError("isotonic 校准参数非法")
    else:
        raise ModelValidationError(
            f"模型校准方法不受支持：{method!r}"
        )


def load_probability_model(path: str | Path) -> ProbabilityModel:
    try:
        payload = read_json(path)
    except (OSError, ValueError) as exc:
        raise ModelValidationError(f"读取模型 JSON 失败：{exc}") from exc
    if not isinstance(payload, dict):
        raise ModelValidationError("模型 JSON 根节点必须是对象")
    model = ProbabilityModel(payload)
    validate_probability_model(model)
    return model
