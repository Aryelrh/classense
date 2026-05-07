"""
classense/storage/exporter.py

Lee la base de datos y exporta los datos a CSV o JSON
para análisis en Pandas o Excel.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger
from sqlalchemy import create_engine, text


class Exporter:
    """
    Lee un archivo .db de classense y lo exporta a formatos analizables.

    Uso:
        exp = Exporter("data/sessions/clase_01.db")
        df = exp.emotion_samples()          # DataFrame con todas las muestras
        exp.to_csv("data/reports/clase_01") # guarda CSVs en esa carpeta
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Base de datos no encontrada: {db_path}")

        self._engine = create_engine(f"sqlite:///{self.db_path}")

    # ------------------------------------------------------------------
    # DataFrames
    # ------------------------------------------------------------------

    def sessions(self) -> pd.DataFrame:
        """Devuelve todas las sesiones grabadas."""
        return pd.read_sql("SELECT * FROM sessions", self._engine)

    def frames(self, session_id: int | None = None) -> pd.DataFrame:
        """
        Devuelve todos los frames, opcionalmente filtrados por sesión.
        """
        query = "SELECT * FROM frames"
        if session_id is not None:
            query += f" WHERE session_id = {session_id}"
        return pd.read_sql(query, self._engine)

    def emotion_samples(self, session_id: int | None = None) -> pd.DataFrame:
        """
        El DataFrame más útil para análisis: une frames y emotion_samples
        para tener el timestamp junto a cada emoción.

        Columnas resultantes:
            session_id, frame_number, elapsed_seconds, timestamp,
            face_id, dominant_emotion,
            score_happy, score_neutral, score_sad, score_angry,
            score_surprise, score_fear, score_disgust,
            is_attentive_candidate
        """
        query = """
            SELECT
                f.session_id,
                f.frame_number,
                f.elapsed_seconds,
                f.timestamp,
                f.faces_detected,
                e.face_id,
                e.dominant_emotion,
                e.score_happy,
                e.score_neutral,
                e.score_sad,
                e.score_angry,
                e.score_surprise,
                e.score_fear,
                e.score_disgust,
                e.is_attentive_candidate
            FROM emotion_samples e
            JOIN frames f ON e.frame_id = f.id
        """
        if session_id is not None:
            query += f" WHERE f.session_id = {session_id}"
        query += " ORDER BY f.elapsed_seconds, e.face_id"

        return pd.read_sql(query, self._engine)

    def summary(self, session_id: int | None = None) -> pd.DataFrame:
        """
        Resumen por frame: emoción dominante promedio del grupo en cada momento.
        Útil para graficar la evolución emocional de toda la clase.
        """
        df = self.emotion_samples(session_id)
        if df.empty:
            return df

        score_cols = [
            "score_happy", "score_neutral", "score_sad",
            "score_angry", "score_surprise", "score_fear", "score_disgust",
        ]

        return (
            df.groupby(["session_id", "frame_number", "elapsed_seconds"])[score_cols]
            .mean()
            .reset_index()
        )

    # ------------------------------------------------------------------
    # Exportar a archivos
    # ------------------------------------------------------------------

    def to_csv(self, output_dir: str | Path, session_id: int | None = None) -> None:
        """
        Exporta las tablas principales a CSVs en output_dir.

        Genera:
            sessions.csv
            frames.csv
            emotion_samples.csv
            summary.csv
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        exports = {
            "sessions.csv": self.sessions(),
            "frames.csv": self.frames(session_id),
            "emotion_samples.csv": self.emotion_samples(session_id),
            "summary.csv": self.summary(session_id),
        }

        for filename, df in exports.items():
            path = out / filename
            df.to_csv(path, index=False)
            logger.info(f"Exportado: {path} ({len(df)} filas)")

        logger.info(f"Exportación completa en: {out}")