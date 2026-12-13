import os
from collections.abc import Iterator
from datetime import datetime
from typing import Annotated

from fastapi import Depends
from sqlalchemy import JSON, DateTime, ForeignKey, create_engine, func, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(unique=True)
    password_hash: Mapped[str]


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    ticker: Mapped[str]
    model: Mapped[str] = mapped_column(server_default="tfidf")
    headlines: Mapped[list[str]] = mapped_column(JSON)
    probability_up: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


def init_db() -> None:
    with engine.begin() as conn:
        Base.metadata.create_all(conn)
        # История из первой версии API содержит только прогнозы TF-IDF.
        columns = inspect(conn).get_columns("predictions")
        if not any(column["name"] == "model" for column in columns):
            conn.execute(
                text("ALTER TABLE predictions ADD COLUMN model VARCHAR NOT NULL DEFAULT 'tfidf'")
            )


def get_db() -> Iterator[Session]:
    with Session(engine, expire_on_commit=False) as session:
        yield session


Database = Annotated[Session, Depends(get_db)]
