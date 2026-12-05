"""FastAPI app: the DualKey API under /api and the built frontend (frontend/dist) at /."""
from __future__ import annotations

import asyncio
import functools
import ipaddress
import json
import logging
import mimetypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import config
from .engine import ApiError, Engine

# Windows can map .js to text/plain through the registry; module scripts and wasm need the right types.
for _ext, _type in {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
                    ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".json": "application/json",
                    ".task": "application/octet-stream", ".webmanifest": "application/manifest+json"}.items():
    mimetypes.add_type(_type, _ext)

log = logging.getLogger("dualkey")

# All model work runs on these few threads, which live as long as the server. PyTorch keeps per-thread memory that is
# never freed when a thread ends (measured: 35-108 MB per new thread for MiniFASNet / AASIST / ECAPA). Starlette's
# default thread pool retires idle threads and starts new ones, which made the server grow by about 10 MB per login
# until it ran out of memory. Fixed, long-lived workers keep memory flat.
_WORKERS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dualkey-work")


async def run_in_worker(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(_WORKERS, functools.partial(fn, *args))


def _error(status: int, code: str, message: str, retry_after: float | None = None,
           diagnostics: dict | None = None) -> JSONResponse:
    body = {"error": {"code": code, "message": message}}
    if diagnostics:
        body["error"]["diagnostics"] = diagnostics
    headers = {}
    if retry_after is not None:
        body["error"]["retry_after"] = int(max(1, retry_after))
        headers["Retry-After"] = str(body["error"]["retry_after"])
    return JSONResponse(body, status_code=status, headers=headers)


def _is_loopback(host: str | None) -> bool:
    try:
        ip = ipaddress.ip_address(host or "")
    except ValueError:
        return host in ("testclient", "localhost")   # starlette's TestClient reports "testclient"
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


def _origin_ok(origin: str | None) -> bool:
    if not origin:
        return True
    return (urlparse(origin).hostname or "") in ("localhost", "127.0.0.1", "::1", "[::1]")


def create_app(engine: Engine | None = None, load_in_background: bool = True) -> FastAPI:
    app = FastAPI(title="DualKey", version=config.VERSION, docs_url=None, redoc_url=None, openapi_url=None)
    allow_remote = os.environ.get("DUALKEY_ALLOW_REMOTE") == "1"
    state = {"engine": engine}
    app.add_middleware(GZipMiddleware, minimum_size=500)

    def get_engine() -> Engine:
        eng = state["engine"]
        if eng is None:
            raise ApiError(503, "warming_up", "Models are still loading, try again in a few seconds")
        return eng

    if engine is None:
        def _load():
            eng = Engine(load_models=False)
            state["engine"] = eng
            try:
                eng.load()
                log.info("All models loaded; DualKey is ready")
            except Exception:   # noqa: BLE001 - reported through /api/health, every route fails closed
                log.exception("Loading the models failed; every attempt will answer 503")
        if load_in_background:
            # start warming the models right away; /api/health reports "warming" until they are ready
            threading.Thread(target=_load, name="dualkey-warmup", daemon=True).start()
        else:
            _load()

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return _error(e.status, e.code, e.message, e.retry_after, e.diagnostics)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, e: Exception):
        # a bug or a bad input must never look like "the server stopped": log it fully, answer with a clear JSON error
        log.error("Unexpected error on %s %s", request.method, request.url.path, exc_info=e)
        return _error(500, "internal_error", "Something went wrong on the server while checking this attempt. "
                      "Please start again.")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api"):
            client = request.client.host if request.client else None
            if not allow_remote and (not _is_loopback(client) or not _origin_ok(request.headers.get("origin"))):
                return _error(403, "forbidden", "Only this computer may call the DualKey API")
            # only starting a new attempt counts; every later request needs that attempt's single-use token,
            # whose stage machine already bounds how many requests it can make
            if request.method == "POST" and request.url.path == "/api/challenge" and state["engine"] is not None:
                wait = state["engine"].limiter.hit_ip(client or "?")
                if wait:
                    return _error(429, "rate_limited", f"Too many requests. Wait {int(wait)} s.", wait)
        response = await call_next(request)
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    # ------------------------------------------------------------ info
    @app.get("/api/health")
    def health():
        eng = state["engine"]
        if eng is None:
            return {"status": "warming", "ready": False, "models": {}, "enrolled_users": None, "uptime_s": 0,
                    "version": config.VERSION}
        return eng.health()

    @app.get("/api/config")
    def public_config():
        return get_engine().public_config()

    @app.get("/api/stats")
    def stats():
        return get_engine().store.counters()

    # ------------------------------------------------------------ attempt
    @app.post("/api/challenge")
    async def challenge(request: Request):
        try:
            body = await request.json()
            mode, username, replace = body["mode"], body["username"], body.get("replace", False)
            if not isinstance(mode, str) or not isinstance(username, str) or not isinstance(replace, bool):
                raise TypeError
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ApiError(400, "bad_request", "Body must be JSON {mode, username, replace?}")
        return await run_in_worker(get_engine().new_challenge, mode, username, replace)

    async def _read_frames(frames: list[UploadFile]) -> list[bytes]:
        out = []
        for f in frames:
            data = await f.read(config.MAX_JPEG_BYTES + 1)
            if len(data) > config.MAX_JPEG_BYTES:
                raise ApiError(413, "too_large", "A frame is larger than 1.5 MB")
            out.append(data)
        return out

    def _hints(hints: str | None) -> None:
        """Browser landmarks/pose are accepted for debugging only; they never reach a decision."""
        if hints:
            try:
                json.loads(hints)
            except ValueError:
                raise ApiError(400, "bad_request", "hints must be JSON")

    @app.post("/api/attempt/baseline")
    async def baseline(frames: list[UploadFile] = File(...), hints: str | None = Form(None),
                       x_challenge: str | None = Header(None)):
        eng = get_engine()
        att = eng.attempt(x_challenge)
        _hints(hints)
        data = await _read_frames(frames)
        return await run_in_worker(eng.baseline, att, data)

    @app.post("/api/attempt/step/{index}")
    async def step(index: int, frames: list[UploadFile] = File(...), hints: str | None = Form(None),
                   x_challenge: str | None = Header(None)):
        eng = get_engine()
        att = eng.attempt(x_challenge)
        _hints(hints)
        if not 0 <= index < len(att.actions):
            raise ApiError(400, "bad_request", "Step index out of range")
        data = await _read_frames(frames)
        return await run_in_worker(eng.step, att, index, data)

    @app.post("/api/attempt/face")
    async def face(x_challenge: str | None = Header(None)):
        eng = get_engine()
        att = eng.attempt(x_challenge)
        return await run_in_worker(eng.face_phase, att)

    @app.post("/api/attempt/voice")
    async def voice(audio: UploadFile = File(...), phrase_index: int = Form(0),
                    x_challenge: str | None = Header(None)):
        eng = get_engine()
        att = eng.attempt(x_challenge)
        limit = int(config.MAX_AUDIO_S * 16000 * 4) + 1024
        data = await audio.read(limit + 1)
        if len(data) > limit:
            raise ApiError(413, "too_large", f"Audio must be at most {config.MAX_AUDIO_S:.0f} s")
        return await run_in_worker(eng.voice_phase, att, data, phrase_index)

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    def api_404(rest: str):
        raise ApiError(404, "not_found", "No such API route")

    # ------------------------------------------------------------ frontend (SPA)
    dist = config.FRONTEND_DIST.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if not (dist / "index.html").exists():
            return JSONResponse({"message": "DualKey API is running. Build the frontend (frontend/dist) to see the UI."})
        target = (dist / path).resolve()
        if path and target.is_file() and target.is_relative_to(dist):
            immutable = path.split("/", 1)[0] in ("assets", "fonts", "vision")
            headers = {"Cache-Control": "public, max-age=31536000, immutable" if immutable else "no-cache"}
            return FileResponse(target, headers=headers)
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    return app
