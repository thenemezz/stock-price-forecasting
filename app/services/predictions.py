from sqlalchemy.orm import Session

from app.database import Prediction
from app.ml.model import predict_growth
from app.repositories import predictions as repository
from app.schemas import (
    Forecast,
    ForecastDetails,
    ForecastRequest,
    HistoryDeletion,
    ModelName,
    Ticker,
)


class UnknownVocabularyError(Exception):
    pass


def create_forecast(db: Session, user_id: int, data: ForecastRequest) -> Forecast:
    probability = predict_growth(data.headlines, data.model)
    if probability is None:
        raise UnknownVocabularyError

    record = Prediction(
        user_id=user_id,
        model=data.model,
        ticker=data.ticker,
        headlines=data.headlines,
        probability_up=probability,
    )
    repository.save_prediction(db, record)
    return Forecast.model_validate(record)


def get_history(
    db: Session,
    user_id: int,
    ticker: Ticker | None,
    model: ModelName | None,
    limit: int,
    offset: int,
) -> list[Forecast]:
    records = repository.list_predictions(db, user_id, ticker, model, limit, offset)
    return [Forecast.model_validate(record) for record in records]


def get_details(db: Session, user_id: int, prediction_id: int) -> ForecastDetails | None:
    record = repository.find_prediction(db, user_id, prediction_id)
    return ForecastDetails.model_validate(record) if record is not None else None


def clear_history(db: Session, user_id: int) -> HistoryDeletion:
    return HistoryDeletion(deleted_count=repository.delete_predictions(db, user_id))
