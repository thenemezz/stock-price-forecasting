from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    computed_field,
)

Ticker = Literal["SBER", "GAZP", "LKOH", "ROSN", "GMKN", "NVTK", "YDEX"]
ModelName = Literal["tfidf", "laya"]
Headline = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=500, pattern=r"^[^\x00]+$"),
]


class Info(BaseModel):
    task: str
    model: str
    models: tuple[ModelName, ...]
    default_model: ModelName = "tfidf"
    tickers: tuple[Ticker, ...]


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Error(BaseModel):
    detail: str


class HistoryDeletion(BaseModel):
    deleted_count: int = Field(ge=0, description="Количество удалённых прогнозов", examples=[3])


class Credentials(BaseModel):
    username: str = Field(pattern=r"^[a-zA-Z0-9_]{3,32}$", examples=["sergey"])
    password: SecretStr = Field(min_length=8, max_length=128)


class Account(BaseModel):
    id: int
    username: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelName = Field(
        default="tfidf", description="tfidf — частоты слов, laya — нейросетевые признаки"
    )
    ticker: Ticker = Field(description="Акция, к которой относятся заголовки", examples=["SBER"])
    headlines: list[Headline] = Field(
        min_length=1,
        max_length=200,
        description="Заголовки по одной акции перед одной торговой сессией",
        examples=[["Сбербанк увеличил чистую прибыль за квартал"]],
    )


class Forecast(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    ticker: Ticker
    model: ModelName
    created_at: datetime
    probability_up: float = Field(ge=0, le=1, description="Оценка вероятности роста моделью")

    @computed_field
    def direction(self) -> Literal["up", "down"]:
        return "up" if self.probability_up > 0.5 else "down"


class ForecastDetails(Forecast):
    headlines: list[str]


class Stats(BaseModel):
    total_requests: int
    successful_requests: int
    failed_requests: int
    avg_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
