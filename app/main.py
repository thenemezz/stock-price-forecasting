from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import database
from app.middleware import StatsMiddleware
from app.ml.model import load_laya, load_tfidf
from app.routes import auth, predictions, stats, system


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_tfidf()
    load_laya()
    try:
        yield
    finally:
        database.engine.dispose()


app = FastAPI(
    title="Прогноз движения акций по заголовкам",
    description="Создайте аккаунт в /register, получите JWT в /login и вставьте access_token в Authorize.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Поле input в ошибке валидации может содержать пароль.
    errors = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


app.include_router(system.router)
app.include_router(auth.router)
app.include_router(predictions.router)
app.include_router(stats.router)
app.add_middleware(StatsMiddleware)
