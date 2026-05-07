"""
classense/storage/models.py

Definición de tablas con SQLAlchemy.
Cada clase = una tabla en el archivo .db de SQLite.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Clase base de la que heredan todos los modelos."""
    pass


class Session(Base):
    """
    Una sesión = una clase grabada.
    Se crea una vez al inicio y se cierra al terminar.

    Ejemplo de una fila:
        id=1, profesor="Dr. Mora", tema="Cálculo integral",
        started_at=2026-05-07 08:00:00, ended_at=2026-05-07 09:30:00
    """
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    profesor: Mapped[str | None] = mapped_column(String(200), nullable=True)
    tema: Mapped[str | None] = mapped_column(String(200), nullable=True)
    notas: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    # Relación: una sesión tiene muchos frames
    frames: Mapped[list[Frame]] = relationship(
        "Frame", back_populates="session", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Session id={self.id} tema='{self.tema}' started={self.started_at}>"


class Frame(Base):
    """
    Un frame = un momento en el tiempo dentro de una sesión.
    Se crea cada vez que el detector analiza un frame de video.

    Ejemplo de una fila:
        id=42, session_id=1, frame_number=90, timestamp=2026-05-07 08:03:00,
        elapsed_seconds=180.0, faces_detected=18
    """
    __tablename__ = "frames"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False
    )
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    elapsed_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    faces_detected: Mapped[int] = mapped_column(Integer, default=0)

    # Relaciones
    session: Mapped[Session] = relationship("Session", back_populates="frames")
    emotion_samples: Mapped[list[EmotionSample]] = relationship(
        "EmotionSample", back_populates="frame", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return (
            f"<Frame id={self.id} frame_number={self.frame_number} "
            f"faces={self.faces_detected} elapsed={self.elapsed_seconds:.1f}s>"
        )


class EmotionSample(Base):
    """
    Una muestra de emoción = los scores de UNA cara en UN frame.
    Si hay 20 caras en un frame, se crean 20 EmotionSample para ese frame.

    Ejemplo de una fila:
        id=840, frame_id=42, face_id=3,
        dominant_emotion="neutral",
        score_happy=5.2, score_neutral=81.3, score_sad=3.1, ...
        is_attentive_candidate=True
    """
    __tablename__ = "emotion_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    frame_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("frames.id"), nullable=False
    )
    face_id: Mapped[int] = mapped_column(Integer, nullable=False)
    dominant_emotion: Mapped[str] = mapped_column(String(50), nullable=False)

    # Scores individuales — columnas separadas para facilitar queries en Pandas
    score_happy: Mapped[float] = mapped_column(Float, default=0.0)
    score_neutral: Mapped[float] = mapped_column(Float, default=0.0)
    score_sad: Mapped[float] = mapped_column(Float, default=0.0)
    score_angry: Mapped[float] = mapped_column(Float, default=0.0)
    score_surprise: Mapped[float] = mapped_column(Float, default=0.0)
    score_fear: Mapped[float] = mapped_column(Float, default=0.0)
    score_disgust: Mapped[float] = mapped_column(Float, default=0.0)

    # Posición de la cara en el frame (normalizada 0-1)
    region_x: Mapped[int | None] = mapped_column(Integer, nullable=True)
    region_y: Mapped[int | None] = mapped_column(Integer, nullable=True)
    region_w: Mapped[int | None] = mapped_column(Integer, nullable=True)
    region_h: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Heurística de atención calculada por detector.py
    is_attentive_candidate: Mapped[bool] = mapped_column(Boolean, default=False)

    # Relación
    frame: Mapped[Frame] = relationship("Frame", back_populates="emotion_samples")

    def __repr__(self) -> str:
        return (
            f"<EmotionSample face={self.face_id} "
            f"dominant='{self.dominant_emotion}' "
            f"attentive={self.is_attentive_candidate}>"
        )