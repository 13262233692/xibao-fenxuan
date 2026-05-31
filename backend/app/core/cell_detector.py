from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import Enum


class CellVitality(str, Enum):
    ALIVE = "alive"
    DEAD = "dead"
    UNCERTAIN = "uncertain"


@dataclass
class DetectedCell:
    id: str
    cx: float
    cy: float
    radius: float
    vitality: CellVitality
    confidence: float
    contour_area: float
    mean_intensity: float
    texture_contrast: float
    circularity: float
    bbox: Tuple[int, int, int, int]


@dataclass
class DetectionResult:
    cells: List[DetectedCell]
    dead_cells: List[DetectedCell]
    alive_cells: List[DetectedCell]
    frame_index: int
    processing_time_ms: float
    annotated_frame: Optional[np.ndarray] = None


class DeadCellDetector:
    """
    Machine vision module for dead cell detection in microscopy images.

    Dead cells exhibit distinct morphological features:
    - Membrane blebbing → irregular shape (low circularity)
    - Loss of cytoplasmic content → higher transparency (higher intensity in brightfield)
    - Nuclear condensation → bright/dark spots inside cell
    - Reduced contrast with background → lower texture contrast
    - Cell shrinkage → smaller apparent radius

    Detection pipeline:
    1. Preprocessing (denoising, contrast enhancement)
    2. Cell segmentation (adaptive thresholding + watershed)
    3. Feature extraction per cell (circularity, intensity, texture, size)
    4. Classification via heuristic rules (extensible to ML model)
    """

    def __init__(
        self,
        min_cell_radius: int = 5,
        max_cell_radius: int = 80,
        dead_circularity_threshold: float = 0.65,
        dead_intensity_threshold: float = 0.55,
        dead_texture_threshold: float = 0.35,
        dead_size_ratio_threshold: float = 0.7,
        confidence_threshold: float = 0.6,
    ):
        self.min_cell_radius = min_cell_radius
        self.max_cell_radius = max_cell_radius
        self.dead_circularity_threshold = dead_circularity_threshold
        self.dead_intensity_threshold = dead_intensity_threshold
        self.dead_texture_threshold = dead_texture_threshold
        self.dead_size_ratio_threshold = dead_size_ratio_threshold
        self.confidence_threshold = confidence_threshold
        self._cell_id_counter = 0

    def detect(self, frame: np.ndarray, frame_index: int = 0) -> DetectionResult:
        import time
        start = time.time()

        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        gray = self._preprocess(gray)

        contours = self._segment_cells(gray)

        cells: List[DetectedCell] = []
        for contour in contours:
            cell = self._analyze_cell(contour, gray)
            if cell is not None:
                cells.append(cell)

        dead_cells = [c for c in cells if c.vitality == CellVitality.DEAD]
        alive_cells = [c for c in cells if c.vitality == CellVitality.ALIVE]

        annotated = self._annotate_frame(frame.copy(), cells)

        processing_time = (time.time() - start) * 1000

        return DetectionResult(
            cells=cells,
            dead_cells=dead_cells,
            alive_cells=alive_cells,
            frame_index=frame_index,
            processing_time_ms=processing_time,
            annotated_frame=annotated,
        )

    def _preprocess(self, gray: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)

        return enhanced

    def _segment_cells(self, gray: np.ndarray) -> List[np.ndarray]:
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

        dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.4 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)

        sure_bg = cv2.dilate(binary, kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        if len(sure_bg.shape) == 2:
            three_channel = cv2.cvtColor(sure_bg, cv2.COLOR_GRAY2BGR)
        else:
            three_channel = sure_bg.copy()
        markers = cv2.watershed(three_channel, markers)

        contours = []
        for label in range(2, markers.max() + 1):
            mask = np.uint8(markers == label) * 255
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                contours.append(max(cnts, key=cv2.contourArea))

        return self._filter_contours(contours)

    def _filter_contours(self, contours: List[np.ndarray]) -> List[np.ndarray]:
        filtered = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < np.pi * self.min_cell_radius ** 2:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if radius > self.max_cell_radius:
                continue
            if radius < self.min_cell_radius:
                continue

            filtered.append(cnt)
        return filtered

    def _analyze_cell(self, contour: np.ndarray, gray: np.ndarray) -> Optional[DetectedCell]:
        area = cv2.contourArea(contour)
        if area == 0:
            return None

        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0

        x, y, w, h = cv2.boundingRect(contour)

        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], 0, 255, -1)

        mean_intensity = cv2.mean(gray, mask=mask)[0] / 255.0

        cell_region = gray[y:y+h, x:x+w]
        cell_mask = mask[y:y+h, x:x+w]

        texture_contrast = self._compute_texture_contrast(cell_region, cell_mask)

        size_ratio = area / (np.pi * radius ** 2) if radius > 0 else 0

        vitality, confidence = self._classify_cell(
            circularity=circularity,
            mean_intensity=mean_intensity,
            texture_contrast=texture_contrast,
            size_ratio=size_ratio,
            radius=radius,
        )

        self._cell_id_counter += 1

        return DetectedCell(
            id=f"cell_{self._cell_id_counter}",
            cx=cx,
            cy=cy,
            radius=radius,
            vitality=vitality,
            confidence=confidence,
            contour_area=area,
            mean_intensity=mean_intensity,
            texture_contrast=texture_contrast,
            circularity=circularity,
            bbox=(x, y, w, h),
        )

    def _compute_texture_contrast(self, region: np.ndarray, mask: np.ndarray) -> float:
        if region.size == 0 or mask.size == 0:
            return 0.0

        h, w = region.shape
        if h < 4 or w < 4:
            return 0.0

        gray = np.float64(region)
        dx = np.diff(gray, axis=1)
        dy = np.diff(gray, axis=0)

        mask_dx = mask[:, :-1].astype(bool)
        mask_dy = mask[:-1, :].astype(bool)

        if mask_dx.sum() > 0:
            contrast_x = np.sqrt(np.mean(dx[mask_dx] ** 2))
        else:
            contrast_x = 0.0

        if mask_dy.sum() > 0:
            contrast_y = np.sqrt(np.mean(dy[mask_dy] ** 2))
        else:
            contrast_y = 0.0

        return (contrast_x + contrast_y) / (2 * 255.0)

    def _classify_cell(
        self,
        circularity: float,
        mean_intensity: float,
        texture_contrast: float,
        size_ratio: float,
        radius: float,
    ) -> Tuple[CellVitality, float]:
        dead_signals = 0
        total_signals = 4
        confidence_sum = 0.0

        if circularity < self.dead_circularity_threshold:
            dead_signals += 1
            conf = 1.0 - (circularity / self.dead_circularity_threshold)
            confidence_sum += conf

        if mean_intensity > self.dead_intensity_threshold:
            dead_signals += 1
            conf = (mean_intensity - self.dead_intensity_threshold) / (1.0 - self.dead_intensity_threshold)
            confidence_sum += conf

        if texture_contrast < self.dead_texture_threshold:
            dead_signals += 1
            conf = 1.0 - (texture_contrast / self.dead_texture_threshold)
            confidence_sum += conf

        if size_ratio < self.dead_size_ratio_threshold:
            dead_signals += 1
            conf = 1.0 - (size_ratio / self.dead_size_ratio_threshold)
            confidence_sum += conf

        if dead_signals >= 3:
            vitality = CellVitality.DEAD
            confidence = min(confidence_sum / total_signals, 1.0)
        elif dead_signals >= 2:
            vitality = CellVitality.UNCERTAIN
            confidence = confidence_sum / total_signals * 0.5
        else:
            vitality = CellVitality.ALIVE
            confidence = 1.0 - (confidence_sum / total_signals)

        return vitality, max(0.0, min(1.0, confidence))

    def _annotate_frame(self, frame: np.ndarray, cells: List[DetectedCell]) -> np.ndarray:
        for cell in cells:
            if cell.vitality == CellVitality.DEAD:
                color = (0, 0, 255)
                thickness = 2
            elif cell.vitality == CellVitality.UNCERTAIN:
                color = (0, 165, 255)
                thickness = 1
            else:
                color = (0, 255, 0)
                thickness = 1

            cx, cy = int(cell.cx), int(cell.cy)
            r = int(cell.radius)

            cv2.circle(frame, (cx, cy), r, color, thickness)

            if cell.vitality == CellVitality.DEAD:
                cv2.line(frame, (cx - r, cy - r), (cx + r, cy + r), color, 2)
                cv2.line(frame, (cx + r, cy - r), (cx - r, cy + r), color, 2)

            label = f"{cell.vitality.value[:1].upper()} {cell.confidence:.0%}"
            cv2.putText(frame, label, (cx - 15, cy - r - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

        return frame
