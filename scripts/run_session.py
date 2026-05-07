#!/usr/bin/env python
"""
scripts/run_session.py  —  Etapa 1: prueba en vivo con la webcam.

Uso:
    python scripts/run_session.py              # webcam (índice 0)
    python scripts/run_session.py --source 1  # segunda cámara
    python scripts/run_session.py --source video.mp4
    python scripts/run_session.py --no-preview  # sin ventana (solo logs)
"""

import click
from loguru import logger

from classense.capture.camera import CameraCapture
from classense.vision.detector import EmotionDetector, FaceResult


def on_frame(frame, faces: list[FaceResult]) -> None:
    """Callback simple: imprime en consola lo que ve el detector."""
    if not faces:
        return
    for face in faces:
        logger.info(
            f"Cara {face.face_id} → {face.dominant_emotion:10s} "
            f"| neutral={face.scores.get('neutral', 0):5.1f}% "
            f"| happy={face.scores.get('happy', 0):5.1f}% "
            f"| attentive_candidate={face.is_attentive_candidate}"
        )


@click.command()
@click.option("--source", default=0, show_default=True,
              help="Índice de cámara (0,1...) o ruta a video")
@click.option("--every", default=3, show_default=True,
              help="Analizar 1 de cada N frames")
@click.option("--preview/--no-preview", default=True, show_default=True,
              help="Mostrar ventana de OpenCV con overlay")
@click.option("--preview-backend", default="auto", show_default=True,
              type=click.Choice(["auto", "opencv", "tkinter", "none"]),
              help="Backend de preview para la ventana en Linux")
@click.option("--backend", default="opencv", show_default=True,
              type=click.Choice(["opencv", "retinaface", "mtcnn", "ssd"]),
              help="Backend de detección facial de DeepFace")
def main(source, every, preview, preview_backend, backend):
    """classense — etapa 1: detección facial en tiempo real."""

    # Intentar parsear source como int si es número
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    detector = EmotionDetector(backend=backend)
    cam = CameraCapture(
        source=source,
        process_every_n=every,
        show_preview=preview,
        preview_backend=preview_backend,
        detector=detector,
    )

    logger.info("Iniciando. Presiona 'q' en la ventana para salir.")
    cam.run(on_frame=on_frame)


if __name__ == "__main__":
    main()
