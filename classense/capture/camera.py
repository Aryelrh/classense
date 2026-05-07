"""
classense/capture/camera.py

Captura de video desde cámara o archivo usando OpenCV.
Incluye overlay visual para ver emociones en tiempo real (modo debug).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from loguru import logger

from classense.vision.detector import EmotionDetector, FaceResult

try:
    import cv2
except Exception:  # pragma: no cover - optional runtime dependency
    cv2 = None

try:
    import tkinter as tk
    from PIL import Image, ImageTk
except Exception:  # pragma: no cover - optional runtime dependency
    tk = None
    Image = None
    ImageTk = None

# Colores BGR para el overlay por emoción
EMOTION_COLORS: dict[str, tuple[int, int, int]] = {
    "happy": (0, 215, 255),  # amarillo
    "neutral": (180, 180, 180),  # gris
    "sad": (200, 100, 50),  # azul oscuro
    "angry": (0, 0, 220),  # rojo
    "surprise": (0, 180, 255),  # naranja
    "fear": (130, 0, 180),  # violeta
    "disgust": (0, 150, 80),  # verde oscuro
}


class CameraCapture:
    """
    Abre una cámara o video y ejecuta un loop de captura frame a frame.

    Uso:
        cam = CameraCapture(source=0)          # webcam integrada
        cam = CameraCapture(source="clip.mp4") # video grabado

        cam.run(on_frame=mi_callback)          # loop hasta presionar 'q'
        # o:
        for frame, results in cam.stream():    # iterador
            ...
    """

    def __init__(
        self,
        source: int | str = 0,
        process_every_n: int = 3,  # analiza 1 de cada N frames (rendimiento)
        show_preview: bool = True,  # ventana de OpenCV con overlay
        max_faces: int = 40,  # límite de caras por frame
        preview_backend: str = "auto",
        detector: Optional[EmotionDetector] = None,
    ):
        if process_every_n < 1:
            raise ValueError("process_every_n debe ser >= 1")
        if max_faces < 1:
            raise ValueError("max_faces debe ser >= 1")

        self.source = source
        self.process_every_n = process_every_n
        self.show_preview = show_preview
        self.max_faces = max_faces
        self.preview_backend = preview_backend
        self.detector = detector or EmotionDetector()

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_count = 0
        self._last_results: list[FaceResult] = []
        self._preview_mode: Optional[str] = None
        self._preview_root = None
        self._preview_label = None
        self._preview_photo = None
        self._preview_closed = False

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def run(
        self,
        on_frame: Optional[Callable[[np.ndarray, list[FaceResult]], None]] = None,
        duration_seconds: Optional[float] = None,
    ) -> None:
        """
        Loop de captura bloqueante.

        Args:
            on_frame: callback llamado con (frame, resultados) en cada frame procesado.
            duration_seconds: detiene el loop después de N segundos. None = hasta 'q'.
        """
        self._open()
        self._preview_mode = self._setup_preview()
        if self.show_preview and not self._preview_mode:
            logger.warning(
                "Preview desactivado automáticamente: no hay una sesión gráfica usable o faltan dependencias GUI."
            )

        start = time.time()
        logger.info(
            f"Captura iniciada | fuente={self.source} | proceso cada {self.process_every_n} frames"
        )

        try:
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    logger.info("Fin del video o cámara desconectada.")
                    break

                self._frame_count += 1

                # Analizar solo cada N frames
                if self._frame_count % self.process_every_n == 0:
                    results = self.detector.analyze(frame)
                    results = results[: self.max_faces]
                    self._last_results = results

                    if on_frame:
                        on_frame(frame, self._last_results)

                if self._preview_mode == "opencv":
                    preview = self._draw_overlay(frame.copy(), self._last_results)
                    cv2.imshow("classense — presiona q para salir", preview)
                elif self._preview_mode == "tkinter":
                    preview = self._draw_overlay(frame.copy(), self._last_results)
                    if not self._update_tk_preview(preview):
                        break

                # Salir con 'q' o por duración
                if self._preview_mode == "opencv" and cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if duration_seconds and (time.time() - start) >= duration_seconds:
                    break

        finally:
            self._release()

    def stream(self):
        """
        Generador: yield (frame, resultados) en cada frame procesado.
        Útil para usar en un loop externo sin callbacks.

        Ejemplo:
            for frame, faces in cam.stream():
                guardar_en_db(faces)
        """
        self._open()
        try:
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    break

                self._frame_count += 1
                if self._frame_count % self.process_every_n != 0:
                    continue

                results = self.detector.analyze(frame)
                results = results[: self.max_faces]
                yield frame, results

        finally:
            self._release()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _open(self) -> None:
        if cv2 is None:
            raise RuntimeError(
                "OpenCV no está disponible en este entorno. Instala/rehabilita cv2 para usar CameraCapture."
            )

        source = self.source
        if isinstance(source, str) and not Path(source).exists():
            raise FileNotFoundError(f"Video no encontrado: {source}")

        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la fuente: {source}")

        fps = self._cap.get(cv2.CAP_PROP_FPS)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"Video abierto | {w}x{h} @ {fps:.1f} fps")

    def _setup_preview(self) -> Optional[str]:
        if not self.show_preview or cv2 is None:
            return None

        backend = self.preview_backend.lower().strip()
        if backend == "none":
            return None

        if backend == "opencv":
            return "opencv" if self._has_display() else None

        if backend == "tkinter":
            return self._setup_tk_preview()

        # auto: en Linux preferimos Tkinter para evitar el backend Qt de OpenCV.
        if os.name == "posix":
            return self._setup_tk_preview()

        return "opencv" if self._has_display() else None

    def _has_display(self) -> bool:
        if os.name != "posix":
            return True

        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    def _setup_tk_preview(self) -> Optional[str]:
        if tk is None or Image is None or ImageTk is None:
            return None
        if not self._has_display():
            return None

        try:
            root = tk.Tk()
        except Exception:
            return None

        self._preview_root = root
        self._preview_root.title("classense — presiona q para salir")
        self._preview_root.protocol("WM_DELETE_WINDOW", self._close_preview)
        self._preview_label = tk.Label(self._preview_root)
        self._preview_label.pack()
        self._preview_closed = False
        return "tkinter"

    def _update_tk_preview(self, frame: np.ndarray) -> bool:
        if self._preview_root is None or self._preview_label is None or self._preview_closed:
            return False

        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            self._preview_photo = ImageTk.PhotoImage(image=image)
            self._preview_label.configure(image=self._preview_photo)
            self._preview_root.update_idletasks()
            self._preview_root.update()
            return True
        except Exception:
            return False

    def _close_preview(self) -> None:
        self._preview_closed = True
        if self._preview_root is not None:
            try:
                self._preview_root.destroy()
            except Exception:
                pass
        self._preview_root = None
        self._preview_label = None
        self._preview_photo = None

    def _release(self) -> None:
        if self._cap:
            self._cap.release()
        self._cap = None
        self._close_preview()
        if cv2 is not None:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        logger.info(f"Captura finalizada | {self._frame_count} frames totales")

    def _draw_overlay(self, frame: np.ndarray, results: list[FaceResult]) -> np.ndarray:
        """
        Dibuja bounding boxes y emociones sobre el frame.
        Solo se usa en modo preview — no afecta los datos guardados.
        """
        for face in results:
            r = face.region
            x, y, w, h = r["x"], r["y"], r["w"], r["h"]
            color = EMOTION_COLORS.get(face.dominant_emotion, (200, 200, 200))

            # Bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Etiqueta principal
            label = f"{face.dominant_emotion} ({face.scores.get(face.dominant_emotion, 0):.0f}%)"
            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

            # Mini barra de todas las emociones (debajo del bbox)
            self._draw_emotion_bars(frame, face, x, y + h + 5)

        # Contador de caras
        cv2.putText(
            frame,
            f"Caras: {len(results)}  Frame: {self._frame_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return frame

    def _draw_emotion_bars(
        self, frame: np.ndarray, face: FaceResult, x: int, y: int
    ) -> None:
        """Mini barras horizontales con score de cada emoción."""
        bar_w = 80
        bar_h = 6
        gap = 9

        for i, emotion in enumerate(
            ["happy", "neutral", "sad", "angry", "surprise", "fear"]
        ):
            score = face.scores.get(emotion, 0)
            filled = int(bar_w * score / 100)
            color = EMOTION_COLORS.get(emotion, (150, 150, 150))
            by = y + i * gap

            # Fondo gris
            cv2.rectangle(frame, (x, by), (x + bar_w, by + bar_h), (60, 60, 60), -1)
            # Barra coloreada
            if filled > 0:
                cv2.rectangle(frame, (x, by), (x + filled, by + bar_h), color, -1)
            # Nombre
            cv2.putText(
                frame,
                emotion[:3],
                (x + bar_w + 3, by + bar_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (200, 200, 200),
                1,
            )
