from fastapi import APIRouter

from app.database import Database
from app.repositories.stats import get_stats
from app.schemas import Stats

router = APIRouter(tags=["Статистика"])


@router.get("/stats", summary="Общая статистика запросов к API")
def stats(db: Database) -> Stats:
    """Время ответа в мс за весь период. Без /health, /stats и документации.
    Ошибки — HTTP 4xx и 5xx. До первого вызова значения времени равны null.
    """
    return get_stats(db)
