from __future__ import annotations

import os
from datetime import datetime
from uuid import UUID, uuid4
from typing import Optional

from sqlalchemy import create_engine, Column, String, DateTime, Float, Integer, Text, ForeignKey
from sqlalchemy.orm import sessionmaker, relationship, DeclarativeBase

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "acoustic_tweezers.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(String, primary_key=True, default=lambda: str(uuid4()))
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    status = Column(String, default="active")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    cell_targets = relationship("CellTarget", back_populates="experiment", cascade="all, delete-orphan")
    phase_records = relationship("PhaseRecord", back_populates="experiment", cascade="all, delete-orphan")
    config_snapshot = relationship("ConfigSnapshot", back_populates="experiment", uselist=False, cascade="all, delete-orphan")


class CellTarget(Base):
    __tablename__ = "cell_targets"

    id = Column(String, primary_key=True, default=lambda: str(uuid4()))
    experiment_id = Column(String, ForeignKey("experiments.id"), nullable=False)
    x_position = Column(Float, nullable=False)
    y_position = Column(Float, nullable=False)
    z_position = Column(Float, nullable=False)
    radius = Column(Float, nullable=False)
    density = Column(Float, nullable=False)
    compressibility = Column(Float, nullable=False)
    sequence = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    experiment = relationship("Experiment", back_populates="cell_targets")


class PhaseRecord(Base):
    __tablename__ = "phase_records"

    id = Column(String, primary_key=True, default=lambda: str(uuid4()))
    experiment_id = Column(String, ForeignKey("experiments.id"), nullable=False)
    phase_matrix = Column(Text, nullable=False)
    amplitude_matrix = Column(Text, nullable=False)
    convergence_error = Column(Float, nullable=False)
    calculation_time = Column(Float, nullable=False)
    iterations = Column(Integer, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)

    experiment = relationship("Experiment", back_populates="phase_records")


class ConfigSnapshot(Base):
    __tablename__ = "config_snapshots"

    id = Column(String, primary_key=True, default=lambda: str(uuid4()))
    experiment_id = Column(String, ForeignKey("experiments.id"), nullable=False, unique=True)
    frequency = Column(Float, nullable=False)
    sound_speed = Column(Float, nullable=False)
    medium_density = Column(Float, nullable=False)
    medium_compressibility = Column(Float, nullable=False)
    grid_resolution = Column(Integer, nullable=False)
    optimization_iterations = Column(Integer, nullable=False)
    convergence_threshold = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    experiment = relationship("Experiment", back_populates="config_snapshot")


def init_db() -> None:
    """Initialize the database and create tables."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Get database session dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
