from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from app.database import Database
from app.routes.auth import CurrentUser
from app.schemas import (
    Error,
    Forecast,
    ForecastDetails,
    ForecastRequest,
    HistoryDeletion,
    ModelName,
    Ticker,
)
from app.services import predictions as service

router = APIRouter(tags=["Прогнозы"], responses={401: {"model": Error}})


@router.post(
    "/forward",
    status_code=201,
    summary="Сделать и сохранить прогноз",
    responses={400: {"model": Error}},
)
def forward(data: ForecastRequest, user: CurrentUser, db: Database) -> Forecast:
    """Тикер используется для истории. Модель анализирует только переданные заголовки."""
    try:
        return service.create_forecast(db, user.id, data)
    except service.UnknownVocabularyError as exc:
        raise HTTPException(400, "В заголовках нет слов из словаря модели") from exc


@router.get("/history", summary="Мои прогнозы, сначала новые")
def history(
    user: CurrentUser,
    db: Database,
    ticker: Ticker | None = None,
    model: ModelName | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Forecast]:
    return service.get_history(db, user.id, ticker, model, limit, offset)


@router.get(
    "/history/{prediction_id}",
    summary="Мой прогноз с исходными заголовками",
    responses={404: {"model": Error}},
)
def details(prediction_id: int, user: CurrentUser, db: Database) -> ForecastDetails:
    forecast = service.get_details(db, user.id, prediction_id)
    if forecast is None:
        raise HTTPException(404, "Прогноз не найден")
    return forecast


@router.delete("/history", summary="Удалить все мои прогнозы")
def delete_history(user: CurrentUser, db: Database) -> HistoryDeletion:
    """Безвозвратно удаляет всю историю текущего пользователя по всем тикерам и моделям.
    Если история пуста, возвращает deleted_count = 0.
    """
    return service.clear_history(db, user.id)
