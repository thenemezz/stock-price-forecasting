from time import perf_counter

from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.repositories.stats import record_request

EXCLUDED = {
    "/health",
    "/stats",
    "/openapi.json",
    "/docs",
    "/docs/oauth2-redirect",
    "/redoc",
}


class StatsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].rstrip("/") in EXCLUDED:
            await self.app(scope, receive, send)
            return

        start = perf_counter()
        status = 500
        elapsed: float | None = None

        async def capture(message: Message) -> None:
            nonlocal status, elapsed
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body" and not message.get("more_body"):
                elapsed = perf_counter() - start
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            if elapsed is None:
                elapsed = perf_counter() - start
            await run_in_threadpool(record_request, status, elapsed * 1000)
