import logging

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import database
from app.database import RequestMetric
from app.schemas import Stats

logger = logging.getLogger(__name__)


def record_request(status_code: int, duration_ms: float) -> None:
    try:
        with Session(database.engine) as db, db.begin():
            db.add(RequestMetric(status_code=status_code, duration_ms=duration_ms))
    except SQLAlchemyError:
        logger.exception("Не удалось сохранить статистику запроса")


def get_stats(db: Session) -> Stats:
    duration = RequestMetric.duration_ms
    query = select(
        func.count().label("total_requests"),
        func.count().filter(RequestMetric.status_code < 400).label("successful_requests"),
        func.count().filter(RequestMetric.status_code >= 400).label("failed_requests"),
        func.avg(duration).label("avg_ms"),
        func.percentile_cont(0.50).within_group(duration).label("p50_ms"),
        func.percentile_cont(0.95).within_group(duration).label("p95_ms"),
        func.percentile_cont(0.99).within_group(duration).label("p99_ms"),
    )
    return Stats.model_validate(db.execute(query).mappings().one())
