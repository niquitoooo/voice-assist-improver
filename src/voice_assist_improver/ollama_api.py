"""Ollama-compatible HTTP API (what Home Assistant's Ollama integration talks to).

The app sits behind HA's "Ollama" conversation agent. Every request that reaches it is a fallback: Assist
could not handle the phrase locally. Each one is answered by the backend and recorded for later analysis.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from . import chime
from .analysis import Analyzer
from .backends import Backend, ChatRequest, Done, TextDelta, ToolCall, ToolResult
from .budget import Budget
from .config import Settings
from .i18n import t
from .learn import Learner
from .memory import LOOKBACK_SECONDS, attach_tool_traces, index_interactions
from .models import ModelCatalog
from .store import Store
from .ui import build_router

log = logging.getLogger(__name__)

OLLAMA_VERSION = "0.12.0"
MAX_RECORDED_RESULT = 4000  # long enough to keep the "failed" list of an area-wide command
MAX_RECORDED_HISTORY = 400


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _history_entry(message: dict) -> dict:
    """What the caller sent before the current turn, kept short, to diagnose conversation problems.
    Roles and the presence of tool calls are kept because they show what the caller does not pass on."""
    entry = {"role": message.get("role"), "content": str(message.get("content") or "")[:MAX_RECORDED_HISTORY]}
    if message.get("tool_calls"):
        entry["tool_calls"] = len(message["tool_calls"])
    return entry


def create_app(settings: Settings, backend: Backend, store: Store, budget: Budget | None = None,
               analyzer: Analyzer | None = None, catalog: ModelCatalog | None = None,
               learner: Learner | None = None) -> FastAPI:
    networks = [ipaddress.ip_network(n, strict=False) for n in settings.allowed_networks]
    learning: set[asyncio.Task] = set()  # keep references so running tasks are not garbage collected
    ui_networks = [ipaddress.ip_network(n, strict=False) for n in settings.ui_networks]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        schedule = asyncio.create_task(analyzer.loop()) if analyzer and settings.analysis_hour >= 0 else None
        yield
        if schedule:
            schedule.cancel()
        await backend.close()

    app = FastAPI(title="voice-assist-improver", lifespan=lifespan)

    @app.middleware("http")
    async def network_filter(request: Request, call_next):
        host = request.client.host if request.client else ""
        # The UI has its own, stricter allow-list (in Home Assistant: only the ingress gateway).
        scope = ui_networks if request.url.path.startswith("/ui") else networks
        try:
            ip = ipaddress.ip_address(host)
            allowed = any(ip in n for n in scope)
        except ValueError:
            allowed = False
        if not allowed:
            log.warning("request denied for %s", host or "?")
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return await call_next(request)

    app.include_router(build_router(settings, store, backend, analyzer, catalog))

    def resolve_model(name: str | None) -> str | None:
        base = (name or settings.models[0]).split(":")[0]
        # Any "claude-*" name is passed through, so new models work without an app update.
        return base if base in settings.models or base.startswith("claude-") else None

    @app.get("/")
    async def root():
        return PlainTextResponse("Ollama is running")

    @app.get("/api/version")
    async def version():
        return {"version": OLLAMA_VERSION}

    @app.get("/api/tags")
    async def tags():
        names = list(settings.models)
        if catalog is not None:
            live = [m["id"] for m in await catalog.list()]
            if live:
                names = ["default", *live]
        return {"models": [
            {"name": f"{m}:latest", "model": f"{m}:latest", "modified_at": _now(), "size": 0, "digest": "",
             "details": {"format": "api", "family": "llm", "families": ["llm"],
                         "parameter_size": "", "quantization_level": ""}}
            for m in names
        ]}

    @app.post("/api/show")
    async def show(request: Request):
        body = await request.json()
        if resolve_model(body.get("model") or body.get("name")) is None:
            return JSONResponse({"error": "model not found"}, status_code=404)
        return {"details": {"family": "llm"}, "model_info": {}, "capabilities": ["completion"]}

    @app.post("/api/chat")
    async def chat(request: Request):
        body = await request.json()
        model = resolve_model(body.get("model"))
        if model is None:
            return JSONResponse({"error": f"model '{body.get('model')}' not found"}, status_code=404)
        raw_messages = body.get("messages") or []
        system = "\n".join(
            m["content"] for m in raw_messages if m.get("role") == "system" and m.get("content")) or None
        if settings.chime:  # an earlier reply that was only the sound comes back blank
            raw_messages = [{**m, "content": chime.DONE}
                            if m.get("role") == "assistant" and not (m.get("content") or "").strip() else m
                            for m in raw_messages]
        turns = [m for m in raw_messages
                 if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]
        stream = body.get("stream", True)
        name = body.get("model") or model
        caller = request.client.host if request.client else "unknown"
        if len(turns) > 1:  # earlier turns: give back the tool calls Home Assistant never sees
            index = index_interactions(store.interactions_since(time.time() - LOOKBACK_SECONDS))
            turns = attach_tool_traces(turns, index)
        req = ChatRequest(model=model, messages=turns, system=system, client=caller)
        history = [_history_entry(m) for m in raw_messages if m.get("role") != "system"][:-1]
        started = time.monotonic()

        async def events() -> AsyncIterator[str]:
            """Yield reply text chunks; record the interaction when the stream ends, however it ends."""
            parts: list[str] = []
            tools: list[dict] = []
            first_ms: int | None = None
            error: str | None = None
            usage: dict | None = None
            finished = False
            held = ""  # start of a reply that may turn out to be only the sound
            player = await chime.find_player(settings) if settings.chime else None
            if player:
                req.system = f"{system}\n\n{chime.PROMPT}" if system else chime.PROMPT
            try:
                if budget is not None and budget.exceeded():
                    error = "budget_exceeded"
                    message = t(settings.language, "budget_reached")
                    parts.append(message)
                    yield message
                    return
                async for ev in backend.stream(req):
                    if isinstance(ev, TextDelta):
                        if first_ms is None:
                            first_ms = int((time.monotonic() - started) * 1000)
                        held += ev.text
                        if player and chime.may_be_done(held):
                            continue
                        player = None  # it is speaking: no sound
                        parts.append(held)
                        yield held
                        held = ""
                    elif isinstance(ev, ToolCall):
                        held = ""  # what counts is what it says after the last action
                        tools.append({"id": ev.id, "name": ev.name, "input": ev.input, "step": ev.step})
                    elif isinstance(ev, ToolResult):
                        for tool in tools:
                            if ev.id and tool.get("id") == ev.id:
                                tool["result"] = ev.output[:MAX_RECORDED_RESULT]
                                tool["is_error"] = ev.is_error
                    elif isinstance(ev, Done):
                        usage, finished = ev.usage, True
                        break
                if chime.is_done(held):
                    if not chime.carried_out(tools):
                        held = t(settings.language, "not_confirmed")
                    elif await chime.play(settings, player):
                        parts.append(chime.DONE)
                        held = ""
                        yield " "  # nothing to say, but Home Assistant takes no reply at all as an error
                    else:
                        held = t(settings.language, "learned_done")
                if held:
                    parts.append(held)
                    yield held
            except Exception as exc:  # fail soft: speak an apology instead of an HTTP error
                error = f"{type(exc).__name__}: {exc}"
                log.error("backend failed: %s", error)
                if not parts:
                    apology = t(settings.language, "backend_error")
                    parts.append(apology)
                    yield apology
            finally:
                try:
                    last_user = next((m["content"] for m in reversed(turns) if m["role"] == "user"), "")
                    interaction_id = store.add_interaction(
                        utterance=last_user.strip(), reply="".join(parts), client=caller,
                        model=(usage or {}).get("model", model),
                        backend=backend.name, tools=tools,
                        latency_ms=int((time.monotonic() - started) * 1000),
                        first_text_ms=first_ms, error=error, usage=usage, history=history)
                    if learner is not None and tools and finished and error is None:
                        task = asyncio.create_task(
                            learner.learn(interaction_id, last_user.strip(), "".join(parts), tools))
                        learning.add(task)
                        task.add_done_callback(learning.discard)
                except Exception:  # recording must never break the voice path
                    log.exception("could not record the interaction")

        def chunk(text: str) -> bytes:
            return (json.dumps({"model": name, "created_at": _now(),
                                "message": {"role": "assistant", "content": text}, "done": False},
                               ensure_ascii=False) + "\n").encode()

        def final(total: str) -> dict:
            elapsed = int((time.monotonic() - started) * 1e9)
            return {"model": name, "created_at": _now(),
                    "message": {"role": "assistant", "content": "" if stream else total},
                    "done": True, "done_reason": "stop", "total_duration": elapsed,
                    "load_duration": 0, "prompt_eval_count": 0, "prompt_eval_duration": 0,
                    "eval_count": len(total.split()), "eval_duration": 0}

        if not stream:
            text = "".join([c async for c in events()])
            return JSONResponse(final(text))

        async def body_stream():
            total: list[str] = []
            async for text in events():
                total.append(text)
                yield chunk(text)
            yield (json.dumps(final("".join(total)), ensure_ascii=False) + "\n").encode()

        return StreamingResponse(body_stream(), media_type="application/x-ndjson")

    return app
