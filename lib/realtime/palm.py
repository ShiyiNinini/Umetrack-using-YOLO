"""Standalone MediaPipe palm-detector preprocessing and TFLite inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence
import zipfile

import cv2
import numpy as np


PALM_INPUT_SIZE = 192
PALM_NUM_BOXES = 2016
PALM_NUM_COORDS = 18
PALM_NUM_KEYPOINTS = 7


def extract_palm_model(task_path, output_path) -> Path:
    """Extract only hand_detector.tflite from a MediaPipe .task bundle."""
    task_path = Path(task_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if not task_path.is_file():
        raise FileNotFoundError(f"MediaPipe task bundle not found: {task_path}")
    with zipfile.ZipFile(task_path) as bundle:
        matches = [
            name
            for name in bundle.namelist()
            if Path(name).name == "hand_detector.tflite"
        ]
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one hand_detector.tflite in "
                f"{task_path}, found {len(matches)}"
            )
        model_bytes = bundle.read(matches[0])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(model_bytes)
    return output_path


@dataclass(frozen=True)
class LetterboxTransform:
    source_width: int
    source_height: int
    scale: float
    pad_x: float
    pad_y: float
    target_size: int = PALM_INPUT_SIZE

    def source_to_model(self, pixels: np.ndarray) -> np.ndarray:
        pixels = np.asarray(pixels, dtype=np.float64)
        return pixels * self.scale + np.array([self.pad_x, self.pad_y])

    def model_to_source(self, pixels: np.ndarray) -> np.ndarray:
        pixels = np.asarray(pixels, dtype=np.float64)
        return (
            pixels - np.array([self.pad_x, self.pad_y], dtype=np.float64)
        ) / self.scale


@dataclass(frozen=True)
class PalmDetection:
    """Palm box and seven palm keypoints in source-image pixels."""

    bbox: np.ndarray
    keypoints: np.ndarray
    score: float

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (np.asarray(self.bbox[:2]) + np.asarray(self.bbox[2:]))

    @property
    def pixels(self) -> np.ndarray:
        """Compatibility with the existing single-view liveness matcher."""
        return self.keypoints


def letterbox_image(
    image: np.ndarray, target_size: int = PALM_INPUT_SIZE
) -> tuple:
    """Convert gray/BGR input to a letterboxed RGB float tensor."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unsupported palm-detector image shape: {image.shape}")
    source_height, source_width = rgb.shape[:2]
    scale = min(target_size / source_width, target_size / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    pad_x = (target_size - resized_width) // 2
    pad_y = (target_size - resized_height) // 2
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
    transform = LetterboxTransform(
        source_width=source_width,
        source_height=source_height,
        scale=scale,
        pad_x=float(pad_x),
        pad_y=float(pad_y),
        target_size=target_size,
    )
    return canvas.astype(np.float32)[None, ...] / 255.0, transform


def generate_palm_anchors(
    input_size: int = PALM_INPUT_SIZE,
    min_scale: float = 0.1484375,
    max_scale: float = 0.75,
    strides: Sequence[int] = (8, 16, 16, 16),
) -> np.ndarray:
    """Generate the 2016 fixed-size SSD anchors used by palm_detection_lite."""
    num_layers = len(strides)
    scales = [
        min_scale + (max_scale - min_scale) * layer / (num_layers - 1)
        for layer in range(num_layers)
    ]
    anchors = []
    layer = 0
    while layer < num_layers:
        last_same_stride = layer
        anchor_count = 0
        while (
            last_same_stride < num_layers
            and strides[last_same_stride] == strides[layer]
        ):
            next_scale = (
                1.0
                if last_same_stride == num_layers - 1
                else scales[last_same_stride + 1]
            )
            # One square anchor at the layer scale and one interpolated square
            # anchor. With fixed_anchor_size both are represented as 1x1.
            anchor_count += 2
            _ = np.sqrt(scales[last_same_stride] * next_scale)
            last_same_stride += 1
        stride = strides[layer]
        feature_width = int(np.ceil(input_size / stride))
        feature_height = int(np.ceil(input_size / stride))
        for y in range(feature_height):
            for x in range(feature_width):
                center_x = (x + 0.5) / feature_width
                center_y = (y + 0.5) / feature_height
                anchors.extend(
                    (center_x, center_y, 1.0, 1.0)
                    for _ in range(anchor_count)
                )
        layer = last_same_stride
    result = np.asarray(anchors, dtype=np.float32)
    if input_size == PALM_INPUT_SIZE and result.shape != (PALM_NUM_BOXES, 4):
        raise AssertionError(f"Unexpected palm anchor shape: {result.shape}")
    return result


def _intersection_over_union(first: np.ndarray, second: np.ndarray) -> float:
    top_left = np.maximum(first[:2], second[:2])
    bottom_right = np.minimum(first[2:], second[2:])
    size = np.maximum(bottom_right - top_left, 0.0)
    intersection = float(size[0] * size[1])
    first_size = np.maximum(first[2:] - first[:2], 0.0)
    second_size = np.maximum(second[2:] - second[:2], 0.0)
    union = float(
        first_size[0] * first_size[1]
        + second_size[0] * second_size[1]
        - intersection
    )
    return intersection / union if union > 0.0 else 0.0


def weighted_non_max_suppression(
    detections: Sequence[PalmDetection], iou_threshold: float = 0.3
) -> List[PalmDetection]:
    """MediaPipe-style weighted NMS, retaining the highest score per cluster."""
    remaining = sorted(detections, key=lambda detection: detection.score, reverse=True)
    merged: List[PalmDetection] = []
    while remaining:
        reference = remaining[0]
        cluster = [
            detection
            for detection in remaining
            if detection is reference
            or _intersection_over_union(reference.bbox, detection.bbox)
            > iou_threshold
        ]
        cluster_ids = {id(detection) for detection in cluster}
        remaining = [
            detection
            for detection in remaining
            if id(detection) not in cluster_ids
        ]
        weights = np.asarray([detection.score for detection in cluster])
        total = float(weights.sum())
        bbox = sum(
            detection.bbox * weight
            for detection, weight in zip(cluster, weights)
        ) / total
        keypoints = sum(
            detection.keypoints * weight
            for detection, weight in zip(cluster, weights)
        ) / total
        merged.append(
            PalmDetection(
                bbox=np.asarray(bbox, dtype=np.float64),
                keypoints=np.asarray(keypoints, dtype=np.float64),
                score=max(detection.score for detection in cluster),
            )
        )
    return merged


def decode_palm_outputs(
    raw_boxes: np.ndarray,
    raw_scores: np.ndarray,
    anchors: np.ndarray,
    transform: LetterboxTransform,
    score_threshold: float = 0.3,
    nms_iou: float = 0.3,
) -> List[PalmDetection]:
    """Decode raw palm detector tensors into source-image pixel detections."""
    raw_boxes = np.asarray(raw_boxes, dtype=np.float32).reshape(-1, PALM_NUM_COORDS)
    raw_scores = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
    anchors = np.asarray(anchors, dtype=np.float32).reshape(-1, 4)
    if len(raw_boxes) != len(raw_scores) or len(raw_boxes) != len(anchors):
        raise ValueError(
            "Palm box, score, and anchor counts must match: "
            f"{len(raw_boxes)}, {len(raw_scores)}, {len(anchors)}"
        )
    scores = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -80.0, 80.0)))
    detections: List[PalmDetection] = []
    for raw, score, anchor in zip(raw_boxes, scores, anchors):
        if score < score_threshold:
            continue
        center = raw[:2] / PALM_INPUT_SIZE * anchor[2:] + anchor[:2]
        size = raw[2:4] / PALM_INPUT_SIZE * anchor[2:]
        model_bbox = np.concatenate((center - size * 0.5, center + size * 0.5))
        model_bbox *= transform.target_size
        bbox_points = transform.model_to_source(model_bbox.reshape(2, 2)).reshape(4)
        keypoints = raw[4:].reshape(PALM_NUM_KEYPOINTS, 2)
        keypoints = keypoints / PALM_INPUT_SIZE * anchor[2:] + anchor[:2]
        keypoints = transform.model_to_source(keypoints * transform.target_size)
        detections.append(
            PalmDetection(
                bbox=np.asarray(bbox_points, dtype=np.float64),
                keypoints=np.asarray(keypoints, dtype=np.float64),
                score=float(score),
            )
        )
    return weighted_non_max_suppression(detections, iou_threshold=nms_iou)


class LiteRTPalmDetector:
    """Lazy ai-edge-litert wrapper for MediaPipe's palm detector model."""

    def __init__(
        self,
        model_path: str,
        score_threshold: float = 0.3,
        nms_iou: float = 0.3,
        interpreter=None,
    ) -> None:
        self.model_path = str(Path(model_path).expanduser().resolve())
        self.score_threshold = float(score_threshold)
        self.nms_iou = float(nms_iou)
        if interpreter is None:
            if not Path(self.model_path).is_file():
                raise FileNotFoundError(
                    f"Palm detector model not found: {self.model_path}. "
                    "Extract hand_detector.tflite from hand_landmarker.task first."
                )
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError as error:
                raise RuntimeError(
                    "Palm bootstrap requires ai-edge-litert==1.3.0 in the "
                    "umetrack environment"
                ) from error
            interpreter = Interpreter(model_path=self.model_path)
        self._interpreter = interpreter
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]
        self._box_output, self._score_output = self._find_outputs(
            self._interpreter.get_output_details()
        )
        self._anchors = generate_palm_anchors()

    @staticmethod
    def _find_outputs(output_details):
        box = None
        score = None
        for detail in output_details:
            shape = tuple(int(value) for value in detail["shape"])
            if len(shape) >= 2 and shape[-2:] == (
                PALM_NUM_BOXES,
                PALM_NUM_COORDS,
            ):
                box = detail
            elif len(shape) >= 2 and shape[-2:] == (PALM_NUM_BOXES, 1):
                score = detail
        if box is None or score is None:
            shapes = [tuple(detail["shape"]) for detail in output_details]
            raise ValueError(f"Unexpected palm detector output tensors: {shapes}")
        return box, score

    def close(self) -> None:
        close = getattr(self._interpreter, "close", None)
        if close is not None:
            close()

    def detect(self, image: np.ndarray) -> List[PalmDetection]:
        tensor, transform = letterbox_image(image)
        expected = tuple(int(value) for value in self._input["shape"])
        if tensor.shape != expected:
            raise ValueError(
                f"Palm model expects input {expected}, generated {tensor.shape}"
            )
        self._interpreter.set_tensor(self._input["index"], tensor)
        self._interpreter.invoke()
        boxes = self._interpreter.get_tensor(self._box_output["index"])
        scores = self._interpreter.get_tensor(self._score_output["index"])
        return decode_palm_outputs(
            boxes,
            scores,
            self._anchors,
            transform,
            score_threshold=self.score_threshold,
            nms_iou=self.nms_iou,
        )
