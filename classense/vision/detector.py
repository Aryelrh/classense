"""Emotion detection helpers used by the capture layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from loguru import logger

try:
    from deepface import DeepFace
    _DEEPFACE_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - optional dependency fallback
    DeepFace = None
    _DEEPFACE_IMPORT_ERROR = exc


@dataclass(slots=True)
class FaceResult:
    region: dict[str, int]
    scores: dict[str, float]
    dominant_emotion: str
    face_id: int = 0
    is_attentive_candidate: bool = False


class EmotionDetector:
    def __init__(
        self,
        backend: str | None = None,
        detector_backend: str = "opencv",
        enforce_detection: bool = True,
    ) -> None:
        self.detector_backend = backend or detector_backend
        self.enforce_detection = enforce_detection

    def analyze(self, frame: np.ndarray) -> list[FaceResult]:
        if frame is None or frame.size == 0:
            return []

        if DeepFace is None:
            if _DEEPFACE_IMPORT_ERROR is not None:
                logger.warning(
                    f"DeepFace no está disponible; no se realizarán detecciones faciales. Motivo: {_DEEPFACE_IMPORT_ERROR}"
                )
            else:
                logger.warning(
                    "DeepFace no está disponible; no se realizarán detecciones faciales."
                )
            return []

        try:
            analysis = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                detector_backend=self.detector_backend,
                enforce_detection=self.enforce_detection,
            )
        except Exception as exc:  # pragma: no cover - runtime safety net
            logger.debug(f"DeepFace.analyze falló o no encontró una cara: {exc}")
            return []

        if isinstance(analysis, dict):
            analysis = [analysis]

        results: list[FaceResult] = []
        for face_index, item in enumerate(analysis, start=1):
            if not isinstance(item, dict):
                continue
            results.append(self._from_analysis_item(item, frame, face_index))

        if not results:
            return []

        for face in results:
            face.is_attentive_candidate = self._is_attentive_candidate(face)

        return results

    def _from_analysis_item(
        self, item: dict[str, Any], frame: np.ndarray, face_id: int
    ) -> FaceResult:
        region = item.get("region") or {}
        scores = item.get("emotion") or {}
        dominant = item.get("dominant_emotion") or self._pick_dominant_emotion(scores)

        return FaceResult(
            face_id=face_id,
            region=self._normalize_region(region, frame),
            scores=self._normalize_scores(scores),
            dominant_emotion=dominant,
        )

    def _pick_dominant_emotion(self, scores: dict[str, Any]) -> str:
        if not scores:
            return "neutral"
        return max(scores.items(), key=lambda item: float(item[1]))[0]

    def _normalize_region(
        self, region: dict[str, Any], frame: np.ndarray
    ) -> dict[str, int]:
        height, width = frame.shape[:2]
        x = int(region.get("x", 0) or 0)
        y = int(region.get("y", 0) or 0)
        w = int(region.get("w", width) or width)
        h = int(region.get("h", height) or height)
        return {"x": max(0, x), "y": max(0, y), "w": max(1, w), "h": max(1, h)}

    def _normalize_scores(self, scores: dict[str, Any]) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for emotion, value in scores.items():
            try:
                normalized[emotion] = float(value)
            except (TypeError, ValueError):
                continue
        return normalized

    def _is_attentive_candidate(self, face: FaceResult) -> bool:
        scores = face.scores
        attentive_score = max(scores.get("happy", 0.0), scores.get("neutral", 0.0))
        low_negative_emotions = max(
            scores.get("angry", 0.0),
            scores.get("sad", 0.0),
            scores.get("fear", 0.0),
            scores.get("disgust", 0.0),
        )
        return attentive_score >= 40.0 and low_negative_emotions < 40.0