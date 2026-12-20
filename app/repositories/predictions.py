from collections.abc import Sequence

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database import Prediction
from app.schemas import ModelName, Ticker


def save_prediction(db: Session, record: Prediction) -> None:
    db.add(record)
    db.commit()


def list_predictions(
    db: Session,
    user_id: int,
    ticker: Ticker | None,
    model: ModelName | None,
    limit: int,
    offset: int,
) -> Sequence[Prediction]:
    query = select(Prediction).where(Prediction.user_id == user_id)
    if ticker:
        query = query.where(Prediction.ticker == ticker)
    if model:
        query = query.where(Prediction.model == model)
    query = query.order_by(Prediction.id.desc()).offset(offset).limit(limit)
    return db.scalars(query).all()


def find_prediction(db: Session, user_id: int, prediction_id: int) -> Prediction | None:
    return db.scalar(
        select(Prediction).where(Prediction.id == prediction_id, Prediction.user_id == user_id)
    )


def delete_predictions(db: Session, user_id: int) -> int:
    statement = delete(Prediction).where(Prediction.user_id == user_id)
    result = db.connection().execute(statement)
    db.commit()
    return result.rowcount
