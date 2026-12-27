import json

import httpx
import pytest
from test_learn import ENTITIES, call

from voice_assist_improver import chime
from voice_assist_improver.backends import Done, TextDelta, ToolCall, ToolResult
from voice_assist_improver.config import Settings
from voice_assist_improver.ha.automations import automation_config, build_plan
from voice_assist_improver.ollama_api import create_app
from voice_assist_improver.store import Store


class Backend:
    name = "fake"

    def __init__(self, texts, tool):
        self.texts, self.tool, self.request = texts, tool, None

    async def stream(self, request):
        self.request = request
        if self.tool:
            yield ToolCall(self.tool["name"], self.tool["input"], self.tool["id"], 0)
            yield ToolResult(self.tool["id"], self.tool["result"], self.tool["is_error"])
        for text in self.texts:
            yield TextDelta(text)
        yield Done()

    async def close(self): ...


ON = call("HassTurnOn", ["light.a"])


async def ask(tmp_path, monkeypatch, texts, tool=ON, player="media_player.echo", plays=True, messages=None):
    played = []

    async def find(_):
        return player

    async def play(_, target):
        played.append(target)
        return plays
    monkeypatch.setattr(chime, "find_player", find)
    monkeypatch.setattr(chime, "play", play)
    settings = Settings(data_dir=tmp_path, language="es", chime="media-source://x.wav")
    store, backend = Store(tmp_path / "x.sqlite3"), Backend(texts, tool)
    app = create_app(settings, backend, store)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app, client=("127.0.0.1", 1)),
                                 base_url="http://t") as c:
        r = await c.post("/api/chat", json={
            "model": "default", "messages": messages or [{"role": "user", "content": "prendé la luz"}]})
    reply = "".join(json.loads(line)["message"]["content"] for line in r.text.splitlines())
    return reply, played, store.interactions_since(0)[0]["reply"], backend.request


@pytest.mark.parametrize("texts", [["OK"], ["O", "K."], ["ok"]])
async def test_a_finished_command_plays_the_sound(tmp_path, monkeypatch, texts):
    reply, played, recorded, request = await ask(tmp_path, monkeypatch, texts)
    assert (reply, played, recorded) == (" ", ["media_player.echo"], "OK")
    assert chime.PROMPT in request.system


@pytest.mark.parametrize(("texts", "options", "expected"), [
    (["O sea", ", ¿cuál?"], {}, "O sea, ¿cuál?"),
    (["Hay ", "veinte grados"], {}, "Hay veinte grados"),
    (["OK"], {"tool": None}, "No estoy seguro"),  # it claims to have done something it did not
    (["OK"], {"tool": call("HassTurnOn", error=True)}, "No estoy seguro"),
    (["OK"], {"plays": False}, "Listo."),
    (["OK"], {"player": None}, "OK"),
])
async def test_everything_else_is_spoken(tmp_path, monkeypatch, texts, options, expected):
    reply, played, recorded, request = await ask(tmp_path, monkeypatch, texts, **options)
    assert reply.startswith(expected) and recorded == reply
    assert len(played) == (options.get("plays") is False)
    assert (request.system is None) == ("player" in options)


async def test_the_model_sees_its_earlier_silent_reply(tmp_path, monkeypatch):
    messages = [{"role": "user", "content": "prendé la luz"}, {"role": "assistant", "content": " "},
                {"role": "user", "content": "apagala"}]
    request = (await ask(tmp_path, monkeypatch, ["OK"], messages=messages))[3]
    assert [m["content"] for m in request.messages] == ["prendé la luz", "OK", "apagala"]


def test_carried_out():
    assert chime.carried_out([call("HassTurnOn", error=True), call("HassTurnOn", ["light.a"], step=1)])
    assert chime.carried_out([{"name": "HassStartTimer", "result": "{}", "step": 0}])
    assert not chime.carried_out([call("HassTurnOn", error=True), call("HassTurnOn", ["light.a"])])
    assert not chime.carried_out([call("HassTurnOn", ["light.a"], failed=[{"id": "light.b"}])])
    assert not chime.carried_out([{"name": "x__GetLiveContext", "result": "x"}])


@pytest.mark.parametrize(("answer", "player"), [
    ("media_player.a,", "media_player.a"), ("", None), (",", None), ("media_player.a,media_player.b,", None)])
async def test_find_player_needs_exactly_one(monkeypatch, answer, player):
    async def post(*_):
        return answer
    monkeypatch.setattr(chime, "_post", post)
    assert await chime.find_player(Settings()) == player


def test_a_learned_command_plays_the_sound_or_speaks():
    plan = build_plan("automation", {"actions": [{"service": "light.turn_on", "entity_ids": ["light.a"],
                                                  "data": {}}], "response": "Listo."}, "prendé la luz", ENTITIES)
    assert automation_config(plan, "x", 1)["actions"][-1] == {"set_conversation_response": "Listo."}
    actions = automation_config({**plan, "chime": "media-source://x.wav"}, "x", 1)["actions"]
    assert actions[1] == {"set_conversation_response": "Listo."}  # kept when no speaker heard it
    assert actions[-1]["then"][0]["data"]["media_content_id"] == "media-source://x.wav"
    assert actions[-1]["then"][1] == {"set_conversation_response": ""}
