"""Read the printed text on an ID photo, behind a small interface.

The default, OpenCvTextReader, uses two open-source models from the OpenCV
Model Zoo (Apache-2.0): PP-OCRv3 (DB) to find text and CRNN to read it. It
runs locally, needs no API key, and the OCR text never leaves the server or
gets stored (verification/identity.py keeps only the match result).
Download the models with `python scripts/download_face_models.py`.

A reader that cannot run raises OcrError; the service then refuses to verify
anyone automatically (fail closed), it never skips the identity check.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import List, Protocol

import cv2
import numpy as np

from .images import decode

DETECTOR_MODEL = "text_detection_en_ppocrv3_2023may.onnx"
RECOGNIZER_MODEL = "text_recognition_CRNN_EN_2021sep.onnx"

# CRNN_EN reads lowercase letters and digits; index 0 of its output is the
# CTC blank, so class i is CHARSET[i - 1].
CHARSET = "0123456789abcdefghijklmnopqrstuvwxyz"
# The recognizer takes 32px-high crops of any width. Each crop keeps its own
# aspect ratio: squeezing a long line into the demo's 100x32 garbles it.
RECOGNIZER_HEIGHT = 32
RECOGNIZER_MIN_WIDTH = 100
RECOGNIZER_MAX_WIDTH = 800

# PP-OCRv3 settings from the OpenCV Model Zoo demo.
DETECTOR_SIZE = (736, 736)
DETECTOR_MEAN = (122.67891434, 116.66876762, 104.00698793)
BINARY_THRESHOLD = 0.3
POLYGON_THRESHOLD = 0.5
UNCLIP_RATIO = 2.0
MAX_CANDIDATES = 200

# Large photos are shrunk first; ID text stays well above the detector's needs.
MAX_SIDE = 1600


class OcrError(Exception):
    """The reader itself failed (missing models, undecodable image, ...)."""


class TextReader(Protocol):
    provider: str

    def read(self, image: bytes) -> List[str]:
        """Text lines of the image, top to bottom. Raises OcrError."""


class OpenCvTextReader:
    provider = "opencv_ppocr_crnn"

    def __init__(self, models_dir: Path):
        self._models_dir = Path(models_dir)
        self._detector = None
        self._recognizer = None
        # OpenCV dnn objects are not safe to share across threads.
        self._lock = threading.Lock()

    @property
    def _paths(self):
        return self._models_dir / DETECTOR_MODEL, self._models_dir / RECOGNIZER_MODEL

    @property
    def available(self) -> bool:
        return all(path.is_file() for path in self._paths)

    def _load(self) -> None:
        if self._detector is not None:
            return
        detector_path, recognizer_path = self._paths
        missing = [p.name for p in (detector_path, recognizer_path) if not p.is_file()]
        if missing:
            raise OcrError(
                f"Text models missing ({', '.join(missing)}); "
                "run python scripts/download_face_models.py"
            )
        try:
            detector = cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNet(str(detector_path)))
            detector.setBinaryThreshold(BINARY_THRESHOLD)
            detector.setPolygonThreshold(POLYGON_THRESHOLD)
            detector.setUnclipRatio(UNCLIP_RATIO)
            detector.setMaxCandidates(MAX_CANDIDATES)
            detector.setInputParams(1.0 / 255.0, DETECTOR_SIZE, DETECTOR_MEAN)
            recognizer = cv2.dnn.readNet(str(recognizer_path))
        except cv2.error as error:
            raise OcrError(f"Could not load text models: {error}") from error
        self._detector, self._recognizer = detector, recognizer

    @staticmethod
    def _shrink(image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        scale = MAX_SIDE / max(height, width)
        if scale >= 1:
            return image
        return cv2.resize(image, (round(width * scale), round(height * scale)),
                          interpolation=cv2.INTER_AREA)

    @staticmethod
    def _order(quad: np.ndarray) -> np.ndarray:
        """Corners as top-left, top-right, bottom-right, bottom-left."""
        points = quad.reshape(4, 2).astype(np.float32)
        total = points.sum(axis=1)
        diff = np.diff(points, axis=1).ravel()  # y - x
        return np.array([points[np.argmin(total)], points[np.argmin(diff)],
                         points[np.argmax(total)], points[np.argmax(diff)]], np.float32)

    def _recognize(self, gray: np.ndarray, quad: np.ndarray) -> str:
        corners = self._order(quad)
        box_width = max(np.linalg.norm(corners[1] - corners[0]),
                        np.linalg.norm(corners[2] - corners[3]))
        box_height = max(np.linalg.norm(corners[3] - corners[0]),
                         np.linalg.norm(corners[2] - corners[1]), 1.0)
        height = RECOGNIZER_HEIGHT
        width = int(round(height * box_width / box_height))
        width = min(max(width, RECOGNIZER_MIN_WIDTH), RECOGNIZER_MAX_WIDTH)
        target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                          np.float32)
        transform = cv2.getPerspectiveTransform(corners, target)
        crop = cv2.warpPerspective(gray, transform, (width, height))
        blob = cv2.dnn.blobFromImage(crop, scalefactor=1 / 127.5, size=(width, height),
                                     mean=127.5)
        self._recognizer.setInput(blob)
        output = self._recognizer.forward()  # (steps, 1, classes)
        best = output.reshape(output.shape[0], -1).argmax(axis=1)
        text, previous = [], 0
        for index in best:  # CTC greedy: collapse repeats, drop blanks
            if index != previous and index != 0:
                text.append(CHARSET[index - 1])
            previous = index
        return "".join(text)

    @staticmethod
    def _lines(words) -> List[str]:
        """Group (text, quad) words into lines, top to bottom, left to right."""
        boxes = []
        for text, quad in words:
            ys, xs = quad[:, 1], quad[:, 0]
            boxes.append((float(ys.mean()), float(ys.max() - ys.min()), float(xs.min()), text))
        boxes.sort()
        lines = []  # [center_y, height, [(x, text), ...]]
        for center, height, left, text in boxes:
            if lines and abs(center - lines[-1][0]) < 0.5 * min(height, lines[-1][1]):
                lines[-1][2].append((left, text))
            else:
                lines.append([center, height, [(left, text)]])
        return [" ".join(t for _, t in sorted(parts)) for _, _, parts in lines]

    def read(self, image: bytes) -> List[str]:
        with self._lock:
            self._load()
            picture = decode(image)
            if picture is None:
                raise OcrError("The ID image could not be decoded.")
            picture = self._shrink(picture)
            try:
                quads, _ = self._detector.detect(picture)
                gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
                words = []
                for quad in quads:
                    quad = np.asarray(quad, np.float32).reshape(4, 2)
                    text = self._recognize(gray, quad)
                    if text:
                        words.append((text, quad))
            except cv2.error as error:
                raise OcrError(f"Text reading failed: {error}") from error
        return self._lines(words)


# Second read for a photo whose small print was not read (dark, low
# resolution): brighten and enlarge, then read again. On the device test this
# turned a 720 x 1280 photo with an unread date of birth and ID number into a
# full match.
ENHANCE_CONTRAST = 1.4
ENHANCE_BRIGHTNESS = 25
ENHANCE_SCALE = 2.0


def enhance_for_ocr(image: bytes) -> "bytes | None":
    """A brightened, enlarged copy of an ID photo for a second read, or None
    if the bytes are not a decodable image."""
    import cv2
    import numpy as np

    picture = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        return None
    picture = cv2.convertScaleAbs(picture, alpha=ENHANCE_CONTRAST, beta=ENHANCE_BRIGHTNESS)
    picture = cv2.resize(picture, None, fx=ENHANCE_SCALE, fy=ENHANCE_SCALE,
                         interpolation=cv2.INTER_CUBIC)
    ok, encoded = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return encoded.tobytes() if ok else None
