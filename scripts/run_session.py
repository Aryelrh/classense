#!/usr/bin/env python
"""
scripts/run_session.py  —  Etapa 1: prueba en vivo con la webcam.

Uso:
    python scripts/run_session.py                          # webcam, sin guardar
    python scripts/run_session.py --save                   # webcam, guarda en DB
    python scripts/run_session.py --save --profesor "Dr. Mora" --tema "Cálculo"
    python scripts/run_session.py --source 1               # segunda cámara
    python scripts/run_session.py --source video.mp4       # video grabado
    python scripts/run_session.py --no-preview             # solo logs
"""

import time
from pathlib import Path

import click
from loguru import logger

from classense.capture.camera import CameraCapture
from classense.storage.database import Database
from classense.vision.detector import EmotionDetector, FaceResult


# Estado compartido entre el callback y el loop principal
_state = {
    "db": None,
    "session_id": None,
    "start_time": None,
    "frames_saved": 0,
}


def on_frame(frame, faces: list[FaceResult]) -> None:
    """
    Callback llamado en cada frame analizado.
    Imprime en consola Y guarda en DB si está activa.
    """
    if not faces:
        return

    for face in faces:
        logger.info(
            f"Cara {face.face_id} → {face.dominant_emotion:10s} "
            f"| neutral={face.scores.get('neutral', 0):5.1f}% "
            f"| happy={face.scores.get('happy', 0):5.1f}% "
            f"| attentive={face.is_attentive_candidate}"
        )

    # Guardar en base de datos si está activa
    if _state["db"] is not None:
        elapsed = time.time() - _state["start_time"]
        _state["frames_saved"] += 1

        _state["db"].save_frame(
            session_id=_state["session_id"],
            frame_number=_state["frames_saved"],
            elapsed_seconds=round(elapsed, 2),
            faces=faces,
        )


@click.command()
@click.option(
    "--source", default=0, show_default=True,
    help="Índice de cámara (0, 1...) o ruta a video",
)
@click.option(
    "--every", default=3, show_default=True,
    help="Analizar 1 de cada N frames",
)
@click.option(
    "--preview/--no-preview", default=True, show_default=True,
    help="Mostrar ventana con overlay de emociones",
)
@click.option(
    "--preview-backend", default="auto", show_default=True,
    type=click.Choice(["auto", "opencv", "tkinter", "none"]),
    help="Backend de ventana (relevante en Linux/Wayland)",
)
@click.option(
    "--backend", default="opencv", show_default=True,
    type=click.Choice(["opencv", "retinaface", "mtcnn", "ssd"]),
    help="Backend de detección facial de DeepFace",
)
@click.option(
    "--save", is_flag=True, default=False,
    help="Guardar los datos en SQLite",
)
@click.option(
    "--profesor", default=None,
    help="Nombre del profesor (solo con --save)",
)
@click.option(
    "--tema", default=None,
    help="Tema de la clase (solo con --save)",
)
@click.option(
    "--db-path", default="data/sessions/classense.db", show_default=True,
    help="Ruta al archivo de base de datos",
)
def main(source, every, preview, preview_backend, backend, save, profesor, tema, db_path):
    """classense — etapa 1: detección facial en tiempo real."""

    # Parsear source como int si es número (índice de cámara)
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    # Inicializar base de datos si se pidió guardar
    db = None
    if save:
        db = Database(db_path)
        db.connect()
        session_id = db.start_session(profesor=profesor, tema=tema)

        _state["db"] = db
        _state["session_id"] = session_id
        _state["start_time"] = time.time()

        logger.info(f"Guardando en: {db_path} | session_id={session_id}")
    else:
        logger.info("Modo prueba — los datos NO se guardan. Usa --save para guardar.")

    # Inicializar detector y cámara
    detector = EmotionDetector(backend=backend)
    cam = CameraCapture(
        source=source,
        process_every_n=every,
        show_preview=preview,
        preview_backend=preview_backend,
        detector=detector,
    )

    logger.info("Iniciando. Presiona 'q' en la ventana para salir.")

    try:
        cam.run(on_frame=on_frame)
    finally:
        if db is not None:
            db.end_session(_state["session_id"])
            logger.info(f"Frames guardados: {_state['frames_saved']}")
            db.close()


if __name__ == "__main__":
    main()