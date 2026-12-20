from typing import get_args

from fastapi import APIRouter, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.database import Database
from app.schemas import Error, Health, Info, ModelName, Ticker

router = APIRouter()


@router.get("/info", summary="Что предсказывает модель")
def info() -> Info:
    return Info(
        task="Рост или падение цены от открытия до закрытия следующей торговой сессии",
        model="TF-IDF или Laya + Logistic Regression (ML.ipynb, раздел 13)",
        models=get_args(ModelName),
        tickers=get_args(Ticker),
    )


@router.get("/health", summary="Готовность модели и базы данных", responses={503: {"model": Error}})
def health(db: Database) -> Health:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База данных недоступна") from exc
    return Health()
