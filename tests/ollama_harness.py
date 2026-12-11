"""Shared helpers for the Ollama client tests: a recording MockTransport handler and
canned /api/chat responses. Fixtures that use them live in tests/conftest.py."""

import copy
import json

import httpx
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

BASE_URL = "http://ollama.test:11434/v1"
CHAT_URL = "http://ollama.test:11434/api/chat"


class Person(BaseModel):
    name: str
    age: int


class Recorder:
    """MockTransport handler that replays queued responses and records requests.

    The last queued response repeats once the queue is exhausted.
    """

    def __init__(self, *responses: httpx.Response | Exception):
        self._responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        nxt = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(nxt, Exception):
            raise copy.copy(nxt)
        return nxt

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


def chat_ok(content: str = '{"a": 1}', **extra) -> httpx.Response:
    message = {"role": "assistant", "content": content}
    if "thinking" in extra:
        message["thinking"] = extra.pop("thinking")
    body = {"model": "m", "message": message, "done": True, "done_reason": "stop"}
    body.update(extra)
    return httpx.Response(200, json=body)


def two_messages() -> list[Message]:
    return [
        Message(role="system", content="You extract people."),
        Message(role="user", content="Ada is 36."),
    ]


def error_response(status: int, error: str = "boom") -> httpx.Response:
    return httpx.Response(status, json={"error": error})
