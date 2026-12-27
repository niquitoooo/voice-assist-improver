"""Answer a finished command with a sound on the smart speaker that heard it, instead of speaking.

Home Assistant does not say which speaker a request came from, but that speaker's `assist_satellite` is
"processing" while the request is answered. The sound plays on the media player of the same device.
"""
from __future__ import annotations

import json
import logging

import httpx

from .config import Settings
from .ha.automations import PLAYER, play_data
from .learn import READ_ONLY

log = logging.getLogger(__name__)

DONE = "OK"  # what the model answers, and what is recorded, when the reply is the sound
PROMPT = f"""\
This request came from a smart speaker that plays a short sound when a command was carried out. When you \
controlled something and all of it was done exactly as asked, reply with only {DONE}: the speaker plays the \
sound instead of speaking. In every other case speak as usual and never say {DONE}: when the person asked a \
question or wants information, when something failed or was only partly done, when the request was garbled \
or you had to guess what they meant, or when you need to ask something."""

_FIND = ("{% for s in states.assist_satellite if s.state == 'processing' %}{{ "
         + PLAYER.format(satellite="s.entity_id") + " }},{% endfor %}")


async def _post(settings: Settings, path: str, body: dict) -> str:
    async with httpx.AsyncClient(timeout=3) as client:
        response = await client.post(f"{settings.ha_url}/api/{path}", json=body,
                                     headers={"Authorization": f"Bearer {settings.ha_token}"})
        response.raise_for_status()
        return response.text


async def find_player(settings: Settings) -> str | None:
    """The media player of the speaker being answered; None (so: speak) if there is not exactly one."""
    try:
        answer = await _post(settings, "template", {"template": _FIND})
    except httpx.HTTPError as exc:
        log.warning("could not look for the speaker: %s", type(exc).__name__)
        return None
    players = [p.strip() for p in answer.split(",") if p.strip()]
    return players[0] if len(players) == 1 else None


async def play(settings: Settings, player: str) -> bool:
    try:
        await _post(settings, "services/media_player/play_media",
                    {"entity_id": player, **play_data(settings.chime)})
    except httpx.HTTPError as exc:
        log.warning("could not play the sound: %s", type(exc).__name__)
        return False
    return True


def is_done(text: str) -> bool:
    return text.strip().rstrip(".").upper() == DONE


def may_be_done(text: str) -> bool:
    """True while a reply that is still arriving could turn out to be only DONE."""
    return f"{DONE}.".startswith(text.strip().upper())


def carried_out(tools: list[dict]) -> bool:
    """Whether Home Assistant confirmed it: something was controlled and nothing was left failing."""
    last: dict[str, tuple[bool, int]] = {}  # tool -> (worked, step)
    for tool in tools:
        name = str(tool["name"]).rsplit("__", 1)[-1]
        if name in READ_ONLY:
            continue
        ok = "result" in tool and not tool.get("is_error")
        try:
            ok = ok and not json.loads(tool["result"])["data"]["failed"]
        except (ValueError, KeyError, TypeError):
            pass  # not every tool reports devices
        step = tool.get("step", 0)
        if name in last and last[name][1] == step:  # made together: different things, not a retry
            ok = ok and last[name][0]
        last[name] = (ok, step)
    return bool(last) and all(ok for ok, _ in last.values())
