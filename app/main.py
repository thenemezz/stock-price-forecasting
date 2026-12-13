from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import get_args

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app import auth, predictions
from app.database import Database, engine, init_db
from app.model import load_laya, load_tfidf
from app.schemas import Error, Health, Info, ModelName, Ticker


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_tfidf()
    load_laya()
    init_db()
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(
    title="Прогноз движения акций по заголовкам",
    description="Создайте аккаунт в /register, получите JWT в /login и вставьте access_token в Authorize.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Не возвращаем введённые данные (в том числе пароль) в сообщении об ошибке.
    errors = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/info", summary="Что предсказывает модель")
def info() -> Info:
    return Info(
        task="Рост или падение цены от открытия до закрытия следующей торговой сессии",
        model="TF-IDF или Laya + Logistic Regression (ML.ipynb, раздел 13)",
        models=get_args(ModelName),
        tickers=get_args(Ticker),
    )


@app.get("/health", summary="Готовность модели и базы данных", responses={503: {"model": Error}})
def health(db: Database) -> Health:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База данных недоступна") from exc
    return Health()


app.include_router(auth.router)
app.include_router(predictions.router)
