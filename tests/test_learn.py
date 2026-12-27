import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from test_automations import FakeHA, ent, fake_client

from voice_assist_improver import learn
from voice_assist_improver.backends import Done, TextDelta, ToolCall, ToolResult
from voice_assist_improver.config import Settings
from voice_assist_improver.ha import automations
from voice_assist_improver.ha.automations import clean_sentence
from voice_assist_improver.learn import Learner, NotLearnable, actions_from_tools
from voice_assist_improver.ollama_api import create_app
from voice_assist_improver.store import Store

ENTITIES = [ent("light.a", "A"), ent("climate.aire", "Aire"), ent("cover.persiana", "Persiana"),
            ent("cover.porton", "Portón", device_class="garage"), ent("scene.relax", "Relax"),
            ent("media_player.tele", "Tele"), ent("lock.puerta", "Puerta")]


def call(tool, ids=(), step=0, error=False, failed=(), **arguments):
    ok = json.dumps({"response_type": "action_done", "data": {
        "success": [{"name": "Living", "type": "area", "id": "salon"},
                    *({"name": i, "type": "entity", "id": i} for i in ids)], "failed": list(failed)}})
    return {"id": f"{tool}{step}{ids}", "name": f"intent__{tool}", "input": arguments, "step": step,
            "result": "Error calling tool" if error else ok, "is_error": error}


def test_actions_use_the_devices_that_really_changed():
    tools = [call("HassTurnOff", error=True, name="aire"),
             {"name": "homeassistant__GetLiveContext", "input": {}, "result": "x", "step": 1},
             call("HassTurnOff", ["climate.aire"], step=2, area="Living", domain=["climate"]),
             call("HassTurnOff", ["cover.persiana", "light.a"], step=2),
             call("HassTurnOn", ["scene.relax"], step=2),
             call("HassLightSet", ["light.a"], step=2, brightness=10, color="violet", area="Living"),
             call("HassSetVolume", ["media_player.tele"], step=2, volume_level=4)]
    assert [(a["service"], a["entity_ids"], a["data"]) for a in actions_from_tools(tools, ENTITIES)] == [
        ("climate.turn_off", ["climate.aire"], {}), ("cover.close_cover", ["cover.persiana"], {}),
        ("light.turn_off", ["light.a"], {}), ("scene.turn_on", ["scene.relax"], {}),
        ("light.turn_on", ["light.a"], {"brightness_pct": 10, "color_name": "violet"}),
        ("media_player.volume_set", ["media_player.tele"], {"volume_level": 0.04})]


@pytest.mark.parametrize("tools", [
    [call("HassTurnOn", error=True)],
    # two things asked together, one failed: the later success is not a retry
    [call("HassTurnOn", error=True, name="x"), call("HassTurnOn", ["light.a"])],
    [call("HassTurnOn", ["light.a"], failed=[{"id": "light.b"}])],
    [call("HassStartTimer", ["light.a"])],
    [call("HassTurnOn", ["cover.porton"])],
    [call("HassLightSet", ["light.a"], effect="x")],
    [{"name": "homeassistant__GetLiveContext", "input": {}, "result": "x"}],
])
def test_doubtful_requests_are_not_learned(tools):
    with pytest.raises(NotLearnable):
        actions_from_tools(tools, ENTITIES)


@pytest.mark.parametrize("said, sentence", [
    ("¿Che, prendé el aire?", "Che prendé el aire"), ("Persiana al 30%.", "Persiana al 30%"),
    ("Aire a 21,5 grados.", "Aire a 21,5 grados"), ("Buenas... luz-baja!", "Buenas luz baja")])
def test_sentences_have_no_punctuation_home_assistant_refuses(said, sentence):
    assert clean_sentence(said) == sentence


def test_only_the_accents_that_speech_to_text_forgets_are_dropped():
    assert learn.without_acute("prendé la luz del baño") == "prende la luz del baño"


class Checker:
    """Stands in for the Anthropic client: answers the yes/no question."""

    def __init__(self, answer="It names the device.\n\nYES"):
        self.answer, self.calls, self.messages = answer, [], self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=1, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(usage=usage, content=[SimpleNamespace(type="text", text=self.answer)])


@pytest.fixture
def home(tmp_path, monkeypatch):
    ha = FakeHA()
    monkeypatch.setattr(automations, "_client", lambda settings: fake_client(ha))

    async def entities(_settings):
        return ENTITIES
    monkeypatch.setattr(learn, "fetch_entities", entities)
    store = Store(tmp_path / "x.sqlite3")
    yield Settings(data_dir=tmp_path, language="es", model="claude-haiku-5-5"), store, ha
    store.close()


TOOLS = [call("HassTurnOn", ["climate.aire"])]


async def test_learns_once_and_can_be_forgotten_and_learned_again(home):
    settings, store, ha = home
    learner = Learner(settings, store, Checker())
    iid = store.add_interaction(utterance="Prendé el aire.")
    sid = await learner.learn(iid, "Prendé el aire.", "Listo.", TOOLS)
    config = next(iter(ha.configs.values()))
    assert config["triggers"][0]["command"] == ["Prendé el aire", "Prende el aire"]
    assert config["actions"] == [{"action": "climate.turn_on", "target": {"entity_id": ["climate.aire"]}},
                                 {"set_conversation_response": "Listo."}]
    assert store.cost_since(0) > 0 and store.get_suggestion(sid)["status"] == "done"
    assert await learner.learn(iid, "prende el aire", "Listo.", TOOLS) is None and len(ha.configs) == 1
    app = create_app(settings, None, store)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1)),
                                 base_url="http://app") as client:
        assert (await client.get("/ui/api/suggestions")).json()["suggestions"][0]["learned"] is True
        assert (await client.post(f"/ui/api/suggestions/{sid}/undo")).status_code == 200
    assert not ha.configs and store.get_suggestion(sid) is None
    assert await learner.learn(iid, "Prendé el aire.", "Listo.", TOOLS) is not None


async def test_not_learned_when_the_check_says_no_or_the_reply_is_a_question_or_ha_refuses(home):
    settings, store, ha = home
    assert await Learner(settings, store, Checker("YES, but it depends.\n\nNO")).learn(1, "apagala", "Listo.", TOOLS) is None
    checker = Checker()
    assert await Learner(settings, store, checker).learn(1, "el aire", "¿Lo prendo?", TOOLS) is None
    assert not checker.calls
    ha.fail_on = "automation"
    assert await Learner(settings, store, checker).learn(1, "el aire", "Listo.", TOOLS) is None
    assert not ha.configs and not store.list_suggestions()


async def test_a_waiting_suggestion_is_replaced_and_a_blocked_one_is_respected(home):
    settings, store, _ = home
    learner = Learner(settings, store, Checker())
    old = store.add_suggestion(fingerprint="f", kind="scene", title="x", payload={"sentences": ["prende el aire"]})
    assert await learner.learn(1, "Prendé el aire.", "Listo.", TOOLS) == old
    assert store.get_suggestion(old)["kind"] == "automation"
    store.set_suggestion_status(old, "never")
    assert await learner.learn(1, "Prendé el aire.", "Listo.", TOOLS) is None


async def test_the_chat_endpoint_learns_after_answering(home):
    settings, store, ha = home

    class Backend:
        name = "x"

        async def stream(self, request):
            yield ToolCall("intent__HassTurnOn", {"area": "Living"}, "1")
            yield ToolResult("1", TOOLS[0]["result"])
            yield TextDelta("Listo.")
            yield Done()

        async def close(self):
            return None

    app = create_app(settings, Backend(), store, learner=Learner(settings, store, Checker()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1)),
                                 base_url="http://app") as client:
        await client.post("/api/chat", json={"model": "default", "messages": [
            {"role": "user", "content": "Prendé el aire."}]})
    for _ in range(100):
        if store.list_suggestions("done"):
            break
        await asyncio.sleep(0.01)
    assert len(ha.configs) == 1
