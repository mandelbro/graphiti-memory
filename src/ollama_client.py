"""Graphiti LLM client for Ollama's native /api/chat endpoint.

Spec: docs/discovery/ollama-native-chat-client.md. The response schema is sent as
`format` so Ollama constrains decoding to valid JSON; per-request `options` (e.g.
`num_ctx`) pass through, which the OpenAI-compatible /v1 endpoint cannot do.
"""

import json
import logging
from typing import Any

import httpx
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize
from graphiti_core.llm_client.errors import EmptyResponseError, RateLimitError
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

from .utils.ollama_health_validator import OllamaHealthValidator

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_LLM_MODEL = "gemma4:12b"
DEFAULT_NUM_CTX = 16384
DEFAULT_NUM_PREDICT_CAP = 8192
DEFAULT_REQUEST_TIMEOUT = 300.0
HTTP_LIMITS = httpx.Limits(
    max_connections=10, max_keepalive_connections=5, keepalive_expiry=30.0
)


class OllamaError(Exception):
    """Base for deterministic Ollama failures; never retried by graphiti."""


class OllamaModelNotFoundError(OllamaError):
    pass


class OllamaStructuredOutputUnavailableError(OllamaError):
    pass


class OllamaContextOverflowError(OllamaError):
    pass


class OllamaOutputTruncatedError(OllamaError):
    pass


class OllamaThinkingOnlyModelError(OllamaError):
    pass


def native_root(base_url: str | None) -> str:
    if not base_url:
        return DEFAULT_OLLAMA_URL
    root = base_url.rstrip("/")
    return root.removesuffix("/v1")


def _error_text(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", ""))
    except (ValueError, AttributeError):
        return ""


class OllamaClient(LLMClient):
    def __init__(
        self,
        config: LLMConfig | None = None,
        cache: bool = False,
        model_parameters: dict[str, Any] | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(config, cache)
        self.model_parameters = dict(model_parameters or {})
        self.request_timeout = request_timeout
        self.ollama_root = native_root(self.config.base_url)
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._health_validator = OllamaHealthValidator(self.ollama_root)
        self._thinking_warned_models: set[str] = set()

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        resolved_model = self._resolve_model(model, model_size)
        num_predict = self._effective_num_predict(max_tokens)
        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "think": False,
            "format": response_model.model_json_schema() if response_model else "json",
            "options": self._build_options(num_predict),
        }
        if "keep_alive" in self.model_parameters:
            payload["keep_alive"] = self.model_parameters["keep_alive"]
        http = await self._get_http_client()
        response = await http.post(f"{self.ollama_root}/api/chat", json=payload)
        self._raise_for_status(response, resolved_model)
        return self._parse_content(response.json(), resolved_model, num_predict)

    def _build_options(self, num_predict: int) -> dict[str, Any]:
        # Build order is the D5 precedence, lowest first; do not reorder.
        options: dict[str, Any] = {
            "num_ctx": DEFAULT_NUM_CTX,
            "temperature": self.temperature,
        }
        options.update(
            {
                key: value
                for key, value in self.model_parameters.items()
                if key not in ("keep_alive", "num_predict")
            }
        )
        options["num_predict"] = num_predict
        return options

    def _resolve_model(self, model: str | None, model_size: ModelSize) -> str:
        if model:
            return model
        if model_size == ModelSize.small and self.small_model:
            return self.small_model
        return self.model or DEFAULT_OLLAMA_LLM_MODEL

    def _get_provider_type(self) -> str:
        return "ollama"

    def _effective_num_predict(self, max_tokens: int) -> int:
        cap = self.model_parameters.get("num_predict")
        if not isinstance(cap, int) or cap <= 0:
            cap = DEFAULT_NUM_PREDICT_CAP
        return min(max_tokens, cap)

    def _parse_content(
        self, body: dict[str, Any], model: str, num_predict: int
    ) -> dict[str, Any]:
        message = body.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise EmptyResponseError("Ollama response had no message content")
        content = message["content"] or ""
        thinking = message.get("thinking")

        if body.get("done_reason") == "length":
            if thinking:
                hint = " Thinking consumed the budget."
            elif not content.strip():
                hint = (
                    " If the output is mostly whitespace, try the GGUF tag of the "
                    "model (Ollama #18567)."
                )
            else:
                hint = ""
            raise OllamaOutputTruncatedError(
                f"Output from '{model}' hit the num_predict limit ({num_predict}).{hint}"
            )
        if not content.strip():
            if thinking:
                raise OllamaThinkingOnlyModelError(
                    f"Model '{model}' returned only thinking and no content; "
                    "use an instruct tag of the model."
                )
            raise EmptyResponseError("Ollama returned empty content")
        if thinking and model not in self._thinking_warned_models:
            self._thinking_warned_models.add(model)
            logger.warning("Model '%s' emitted thinking despite think=false", model)

        result = json.loads(content)
        if not isinstance(result, dict):
            raise EmptyResponseError("expected a JSON object")
        return result

    def _raise_for_status(self, response: httpx.Response, model: str) -> None:
        status = response.status_code
        if status < 400:
            return
        if status == 404:
            raise OllamaModelNotFoundError(
                f"Model '{model}' not found on {self.ollama_root}. "
                f"Run: ollama pull {model}"
            )
        if status == 501:
            raise OllamaStructuredOutputUnavailableError(
                f"Ollama at {self.ollama_root} cannot constrain output to a schema "
                "(HTTP 501). Upgrade Ollama or its MLX xgrammar runtime."
            )
        if status == 429:
            raise RateLimitError("Ollama rate limited the request (HTTP 429)")
        if status == 400 and "longer than the context length" in _error_text(response):
            num_ctx = self.model_parameters.get("num_ctx", DEFAULT_NUM_CTX)
            raise OllamaContextOverflowError(
                f"Prompt exceeds the context window (num_ctx={num_ctx}). "
                "Raise model_parameters.num_ctx in config/providers/ollama.yml."
            )
        response.raise_for_status()

    async def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=5.0, read=self.request_timeout, write=30.0, pool=None
                ),
                limits=HTTP_LIMITS,
            )
        return self._http_client

    async def aclose(self) -> None:
        if (
            self._owns_http_client
            and self._http_client
            and not self._http_client.is_closed
        ):
            await self._http_client.aclose()
        await self._health_validator.aclose()

    async def __aenter__(self) -> "OllamaClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def check_health(self) -> tuple[bool, str]:
        return await self._health_validator.check_health()

    async def validate_model_available(self, model: str) -> tuple[bool, str]:
        return await self._health_validator.validate_model_available(model)
