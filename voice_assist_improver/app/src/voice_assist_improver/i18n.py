"""User-facing strings. English is the default; pt-BR and es are also supported."""
from __future__ import annotations

DEFAULT_LANGUAGE = "en"

MESSAGES: dict[str, dict[str, str]] = {
    "en": {
        "backend_error": "Sorry, I couldn't reach the AI service right now.",
        "bad_request": "Sorry, I didn't catch that.",
        "refusal": "Sorry, I can't help with that one.",
        "learned_done": "Done.",
        "not_confirmed": "I'm not sure all of that worked. Please check it.",
        "budget_reached": "The monthly AI budget has been reached, so I can't use the AI service right now.",
        "too_many_steps": "Sorry, that took too many steps and I gave up.",
        "not_configured": "Voice Assist Improver is not set up yet. Add your API key in the app settings.",
    },
    "pt-BR": {
        "backend_error": "Desculpe, não consegui falar com o serviço de IA agora.",
        "bad_request": "Desculpe, não entendi.",
        "refusal": "Desculpe, não posso ajudar com isso.",
        "learned_done": "Pronto.",
        "not_confirmed": "Não tenho certeza de que tudo funcionou. Confira, por favor.",
        "budget_reached": "O orçamento mensal de IA foi atingido; não posso usar o serviço de IA agora.",
        "too_many_steps": "Desculpe, isso exigiu passos demais e eu desisti.",
        "not_configured": "O Voice Assist Improver ainda não foi configurado. "
                          "Coloque sua chave de API nas opções do app.",
    },
    "es": {
        "backend_error": "Perdón, no pude comunicarme con el servicio de IA.",
        "bad_request": "Perdón, no entendí.",
        "refusal": "Perdón, no puedo ayudar con eso.",
        "learned_done": "Listo.",
        "not_confirmed": "No estoy seguro de que haya salido todo bien. Fijate, por favor.",
        "budget_reached": "Se alcanzó el presupuesto mensual de IA; por ahora no puedo usar el servicio.",
        "too_many_steps": "Perdón, eso llevó demasiados pasos y no pude terminarlo.",
        "not_configured": "Voice Assist Improver todavía no está configurado. "
                          "Falta agregar la clave de API en las opciones de la app.",
    },
}

SUPPORTED_LANGUAGES = tuple(MESSAGES)


def normalize_language(language: str | None) -> str:
    """Map 'pt', 'pt_BR'... to 'pt-BR' and 'es', 'es-AR'... to 'es'; anything else is English."""
    key = (language or "").strip().replace("_", "-").lower()
    if key.startswith("pt"):
        return "pt-BR"
    if key.split("-")[0] == "es":
        return "es"
    return DEFAULT_LANGUAGE


def t(language: str | None, key: str) -> str:
    return MESSAGES[normalize_language(language)][key]
