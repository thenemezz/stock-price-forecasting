from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.auth import CurrentUser
from app.database import Database, Prediction
from app.model import predict_growth
from app.schemas import (
    Error,
    Forecast,
    ForecastDetails,
    ForecastRequest,
    ModelName,
    Ticker,
)

router = APIRouter(tags=["Прогнозы"], responses={401: {"model": Error}})


@router.post(
    "/forward",
    status_code=201,
    summary="Сделать и сохранить прогноз",
    responses={400: {"model": Error}},
)
def forward(data: ForecastRequest, user: CurrentUser, db: Database) -> Forecast:
    """Тикер используется для истории. Модель анализирует только переданные заголовки."""
    probability = predict_growth(data.headlines, data.model)
    if probability is None:
        raise HTTPException(400, "В заголовках нет слов из словаря модели")

    record = Prediction(
        user_id=user.id,
        model=data.model,
        ticker=data.ticker,
        headlines=data.headlines,
        probability_up=probability,
    )
    db.add(record)
    db.commit()
    return Forecast.model_validate(record)


@router.get("/history", summary="Мои прогнозы, сначала новые")
def history(
    user: CurrentUser,
    db: Database,
    ticker: Ticker | None = None,
    model: ModelName | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Forecast]:
    query = select(Prediction).where(Prediction.user_id == user.id)
    if ticker:
        query = query.where(Prediction.ticker == ticker)
    if model:
        query = query.where(Prediction.model == model)
    query = query.order_by(Prediction.id.desc()).offset(offset).limit(limit)
    return [Forecast.model_validate(row) for row in db.scalars(query)]


@router.get(
    "/history/{prediction_id}",
    summary="Мой прогноз с исходными заголовками",
    responses={404: {"model": Error}},
)
def details(prediction_id: int, user: CurrentUser, db: Database) -> ForecastDetails:
    record = db.scalar(
        select(Prediction).where(Prediction.id == prediction_id, Prediction.user_id == user.id)
    )
    if record is None:
        raise HTTPException(404, "Прогноз не найден")
    return ForecastDetails.model_validate(record)
