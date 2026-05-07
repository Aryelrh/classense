"""
classense/storage/database.py

Conexión a SQLite y operaciones de escritura.
Toda interacción con la base de datos pasa por aquí.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator

from loguru import logger
from sqlalchemy import create_engine
from sqlalchemy.orm import Session as DBSession
from sqlalchemy.orm import sessionmaker

from classense.storage.models import Base, EmotionSample, Frame, Session
from classense.vision.detector import FaceResult


class Database:
    """
    Maneja la conexión a SQLite y las operaciones de escritura.

    Uso básico:
        db = Database("data/sessions/clase_01.db")
        db.connect()

        session_id = db.start_session(profesor="Dr. Mora", tema="Cálculo")

        for frame, faces in cam.stream():
            db.save_frame(session_id, frame_number, elapsed, faces)

        db.end_session(session_id)
        db.close()

    O como context manager:
        with Database("data/sessions/clase_01.db") as db:
            session_id = db.start_session(...)
            ...
    """

    def __init__(self, db_path: str | Path = "data/sessions/classense.db"):
        self.db_path = Path(db_path)
        self._engine = None
        self._SessionFactory = None

    # ------------------------------------------------------------------
    # Conexión
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Abre la conexión y crea las tablas si no existen."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._engine = create_engine(
            f"sqlite:///{self.db_path}",
            # SQLite no soporta conexiones concurrentes por defecto,
            # check_same_thread=False permite usarlo desde el loop de captura
            connect_args={"check_same_thread": False},
        )

        # Crea todas las tablas definidas en models.py (si no existen ya)
        Base.metadata.create_all(self._engine)
        self._SessionFactory = sessionmaker(bind=self._engine)
        logger.info(f"Base de datos conectada: {self.db_path}")

    def close(self) -> None:
        if self._engine:
            self._engine.dispose()
            logger.info("Conexión a base de datos cerrada.")

    def __enter__(self) -> "Database":
        self.connect()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @contextmanager
    def _session(self) -> Generator[DBSession, None, None]:
        """Context manager interno para manejar transacciones."""
        if self._SessionFactory is None:
            raise RuntimeError("Llama a connect() antes de usar la base de datos.")
        db = self._SessionFactory()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    # ------------------------------------------------------------------
    # Operaciones de sesión de grabación
    # ------------------------------------------------------------------

    def start_session(
        self,
        profesor: str | None = None,
        tema: str | None = None,
        notas: str | None = None,
    ) -> int:
        """
        Crea una nueva sesión de grabación en la base de datos.
        Devuelve el ID de la sesión para usarlo en save_frame().
        """
        with self._session() as db:
            session = Session(
                profesor=profesor,
                tema=tema,
                notas=notas,
                started_at=datetime.utcnow(),
            )
            db.add(session)
            db.flush()  # obtiene el id sin cerrar la transacción
            session_id = session.id

        logger.info(
            f"Sesión iniciada | id={session_id} profesor='{profesor}' tema='{tema}'"
        )
        return session_id

    def end_session(self, session_id: int) -> None:
        """Marca la sesión como terminada con la hora actual."""
        with self._session() as db:
            session = db.get(Session, session_id)
            if session:
                session.ended_at = datetime.utcnow()

        logger.info(f"Sesión finalizada | id={session_id}")

    # ------------------------------------------------------------------
    # Guardar datos de un frame
    # ------------------------------------------------------------------

    def save_frame(
        self,
        session_id: int,
        frame_number: int,
        elapsed_seconds: float,
        faces: list[FaceResult],
    ) -> None:
        """
        Guarda un frame y todas las caras detectadas en él.

        Args:
            session_id: ID devuelto por start_session()
            frame_number: número de frame dentro de la sesión
            elapsed_seconds: segundos transcurridos desde el inicio
            faces: lista de FaceResult del detector
        """
        with self._session() as db:
            # 1. Guardar el frame
            frame = Frame(
                session_id=session_id,
                frame_number=frame_number,
                timestamp=datetime.utcnow(),
                elapsed_seconds=elapsed_seconds,
                faces_detected=len(faces),
            )
            db.add(frame)
            db.flush()  # necesario para obtener frame.id antes de los samples

            # 2. Guardar cada cara detectada en ese frame
            for face in faces:
                sample = self._face_to_sample(face, frame.id)
                db.add(sample)

    def _face_to_sample(self, face: FaceResult, frame_id: int) -> EmotionSample:
        """Convierte un FaceResult del detector en un EmotionSample para la BD."""
        region = face.region or {}
        scores = face.scores or {}

        return EmotionSample(
            frame_id=frame_id,
            face_id=face.face_id,
            dominant_emotion=face.dominant_emotion,
            score_happy=scores.get("happy", 0.0),
            score_neutral=scores.get("neutral", 0.0),
            score_sad=scores.get("sad", 0.0),
            score_angry=scores.get("angry", 0.0),
            score_surprise=scores.get("surprise", 0.0),
            score_fear=scores.get("fear", 0.0),
            score_disgust=scores.get("disgust", 0.0),
            region_x=region.get("x"),
            region_y=region.get("y"),
            region_w=region.get("w"),
            region_h=region.get("h"),
            is_attentive_candidate=face.is_attentive_candidate,
        )