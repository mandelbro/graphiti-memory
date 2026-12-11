"""Unit tests for the native Ollama /api/chat client.

Contract: docs/discovery/ollama-native-chat-client.md. Test numbers in names map to
the spec's Test Plan. [R] tests call `_generate_response` (one request, no base-class
wrapping); [G] tests call `generate_response` (graphiti's public entry, with retries).
"""

import logging
import re

import httpx
import pytest
from graphiti_core.llm_client.errors import EmptyResponseError

from src.ollama_client import (
    OllamaContextOverflowError,
    OllamaModelNotFoundError,
    OllamaOutputTruncatedError,
    OllamaStructuredOutputUnavailableError,
    OllamaThinkingOnlyModelError,
)
from tests.ollama_harness import CHAT_URL, Person, chat_ok, error_response, two_messages


class TestRequestContract:
    """Batch 1: what goes over the wire for a single call."""

    async def test_01_posts_to_native_chat_without_streaming_or_thinking(
        self, make_client
    ):
        client, rec = make_client()

        await client._generate_response(two_messages())

        assert len(rec.requests) == 1
        assert str(rec.requests[0].url) == CHAT_URL
        assert rec.requests[0].method == "POST"
        assert rec.bodies[0]["stream"] is False
        assert rec.bodies[0]["think"] is False

    async def test_02_sends_response_model_schema_as_format(self, make_client):
        client, rec = make_client()

        await client._generate_response(two_messages(), response_model=Person)

        assert rec.bodies[0]["format"] == Person.model_json_schema()

    async def test_03_sends_json_format_without_response_model(self, make_client):
        client, rec = make_client()

        await client._generate_response(two_messages())

        assert rec.bodies[0]["format"] == "json"

    async def test_04_sends_chat_messages_unflattened_in_order(self, make_client):
        client, rec = make_client()

        await client._generate_response(two_messages())

        assert rec.bodies[0]["messages"] == [
            {"role": "system", "content": "You extract people."},
            {"role": "user", "content": "Ada is 36."},
        ]

    @pytest.mark.parametrize(
        "content, expected",
        [
            ('{"a": 1}', {"a": 1}),
            ('{"name": "Ada", "age": 36}', {"name": "Ada", "age": 36}),
            ('{"b": [1, 2]}', {"b": [1, 2]}),
        ],
    )
    async def test_05_returns_parsed_json_content(self, make_client, content, expected):
        client, _ = make_client(chat_ok(content))

        result = await client._generate_response(two_messages())

        assert result == expected


class TestHttpFailures:
    """Batch 2: HTTP status mapping through graphiti's public entry [G]."""

    async def test_06_501_raises_structured_output_unavailable_without_retry(
        self, make_client
    ):
        client, rec = make_client(error_response(501))

        with pytest.raises(OllamaStructuredOutputUnavailableError, match="(?i)upgrade"):
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 1

    @pytest.mark.parametrize("model", ["gemma4:12b", "qwen3.8:27b"])
    async def test_07_404_raises_model_not_found_naming_pull_command(
        self, make_client, model
    ):
        client, rec = make_client(error_response(404, "model not found"), model=model)

        with pytest.raises(
            OllamaModelNotFoundError, match=f"ollama pull {re.escape(model)}"
        ):
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 1

    async def test_08_context_length_400_raises_overflow_without_retry(
        self, make_client
    ):
        body = "the prompt is longer than the context length (20000 > 4096)"
        # Non-default num_ctx so a baked-in 16384 cannot satisfy the message check.
        # Reading num_ctx from model_parameters here is a deliberate pull-forward of D5.
        client, rec = make_client(
            error_response(400, body), model_parameters={"num_ctx": 8192}
        )

        with pytest.raises(OllamaContextOverflowError) as excinfo:
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 1
        assert "8192" in str(excinfo.value)
        assert "model_parameters.num_ctx" in str(excinfo.value)

    async def test_09_other_400_raises_http_status_error_without_retry(
        self, make_client
    ):
        client, rec = make_client(error_response(400, "invalid option"))

        with pytest.raises(httpx.HTTPStatusError):
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 1

    async def test_10_429_is_retried_then_returns_result(self, make_client):
        client, rec = make_client(error_response(429), chat_ok('{"a": 1}'))

        result = await client.generate_response(two_messages(), response_model=Person)

        assert result == {"a": 1}
        assert len(rec.requests) == 2

    async def test_11_connect_error_propagates_without_retry(self, make_client):
        client, rec = make_client(httpx.ConnectError("refused"))

        with pytest.raises(httpx.ConnectError):
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 1

    async def test_12_read_timeout_propagates_without_retry(self, make_client):
        client, rec = make_client(httpx.ReadTimeout("slow"))

        with pytest.raises(httpx.ReadTimeout):
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 1


class TestResponseFailures:
    """Batch 3: classification of 200 responses (D3, D7)."""

    @pytest.mark.parametrize(
        "content, thinking",
        [
            ("{\n  ", None),
            # #18567: whitespace-only output until the cap; (c) must beat (e).
            ("\n\n\n    ", None),
            # (c) must also beat (d): thinking ate the budget.
            ("", "reasoning that used the whole budget"),
        ],
        ids=["partial-json", "whitespace-only", "empty-with-thinking"],
    )
    async def test_13_length_stop_reason_raises_truncated_naming_num_predict(
        self, make_client, content, thinking
    ):
        # graphiti's default max_tokens (16384) stays; 1234 can only come from the
        # model_parameters cap via min(), i.e. the effective num_predict.
        extra = {"thinking": thinking} if thinking else {}
        client, rec = make_client(
            chat_ok(content, done_reason="length", **extra),
            model_parameters={"num_predict": 1234},
        )

        with pytest.raises(OllamaOutputTruncatedError, match="1234"):
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 1

    async def test_14_server_error_is_retried_then_returns_result(self, make_client):
        client, rec = make_client(error_response(500), chat_ok('{"ok": 14}'))

        result = await client.generate_response(two_messages(), response_model=Person)

        assert result == {"ok": 14}
        assert len(rec.requests) == 2

    async def test_15_empty_content_with_thinking_raises_thinking_only_naming_model(
        self, make_client
    ):
        client, rec = make_client(
            chat_ok("", thinking="Let me reason about this..."), model="qwen3.8:27b"
        )

        with pytest.raises(
            OllamaThinkingOnlyModelError, match=re.escape("qwen3.8:27b")
        ):
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 1

    async def test_16_whitespace_content_without_thinking_is_retried(self, make_client):
        # done_reason "stop" and no thinking, so only the empty-content rule applies.
        client, rec = make_client(chat_ok("\n\n  "), chat_ok('{"ok": 16}'))

        result = await client.generate_response(two_messages(), response_model=Person)

        assert result == {"ok": 16}
        assert len(rec.requests) == 2

    async def test_17_invalid_json_content_is_retried(self, make_client):
        client, rec = make_client(chat_ok("not json"), chat_ok('{"ok": 17}'))

        result = await client.generate_response(two_messages(), response_model=Person)

        assert result == {"ok": 17}
        assert len(rec.requests) == 2

    @pytest.mark.parametrize(
        "body",
        [{"done": True}, {"message": {"role": "assistant"}, "done": True}],
        ids=["no-message", "no-content"],
    )
    async def test_18_body_without_message_or_content_is_retried(
        self, make_client, body
    ):
        client, rec = make_client(httpx.Response(200, json=body), chat_ok('{"ok": 18}'))

        result = await client.generate_response(two_messages(), response_model=Person)

        assert result == {"ok": 18}
        assert len(rec.requests) == 2

    @pytest.mark.parametrize("content", ["[1, 2]", "42"], ids=["array", "scalar"])
    async def test_19_non_object_json_content_is_retried(self, make_client, content):
        client, rec = make_client(chat_ok(content), chat_ok('{"ok": 19}'))

        result = await client.generate_response(two_messages(), response_model=Person)

        assert result == {"ok": 19}
        assert len(rec.requests) == 2

    @pytest.mark.parametrize("content", ["", "\n\n  "], ids=["empty", "whitespace"])
    async def test_19b_persistent_empty_content_is_retried_then_raises(
        self, make_client, content
    ):
        client, rec = make_client(chat_ok(content))

        with pytest.raises(EmptyResponseError):
            await client.generate_response(two_messages(), response_model=Person)

        assert len(rec.requests) == 4

    async def test_20_thinking_alongside_content_warns_once_per_model_per_client(
        self, make_client, caplog
    ):
        response = chat_ok('{"ok": 20}', thinking="some reasoning")
        client, _ = make_client(response, model="qwen3.8:27b")
        fresh, _ = make_client(response, model="qwen3.8:27b")

        def warnings() -> list[logging.LogRecord]:
            return [
                r
                for r in caplog.records
                if r.levelno == logging.WARNING and r.name == "src.ollama_client"
            ]

        with caplog.at_level(logging.WARNING, logger="src.ollama_client"):
            first = await client._generate_response(two_messages())
            await client._generate_response(two_messages())
            assert len(warnings()) == 1
            assert "qwen3.8:27b" in warnings()[0].getMessage()

            await client._generate_response(two_messages(), model="other:1b")
            assert len(warnings()) == 2
            assert "other:1b" in warnings()[1].getMessage()

            await fresh._generate_response(two_messages())
            assert len(warnings()) == 3

        assert first == {"ok": 20}


class TestOptionsAndLimits:
    """Batch 4: the `options` block (D5, D6). All [R]: one request, no base wrapping."""

    async def options_for(self, make_client, *, max_tokens=None, **kwargs) -> dict:
        client, rec = make_client(**kwargs)
        call = {} if max_tokens is None else {"max_tokens": max_tokens}
        await client._generate_response(two_messages(), **call)
        return rec.bodies[0]["options"]

    @pytest.mark.parametrize(
        "model_parameters",
        [None, {"top_k": 40}],
        ids=["no-model-parameters", "params-without-num-ctx"],
    )
    async def test_21_defaults_num_ctx_to_16384(self, make_client, model_parameters):
        options = await self.options_for(make_client, model_parameters=model_parameters)

        assert options["num_ctx"] == 16384

    async def test_22_model_parameters_num_ctx_overrides_default(self, make_client):
        options = await self.options_for(
            make_client, model_parameters={"num_ctx": 32768}
        )

        assert options["num_ctx"] == 32768

    @pytest.mark.parametrize(
        "max_tokens, configured, expected",
        [
            (16384, None, 8192),
            (1000, None, 1000),
            (16384, -1, 8192),
            (16384, 0, 8192),
            (16384, 4096, 4096),
            (2000, 4096, 2000),
        ],
        ids=[
            "no-cap",
            "max-below-default",
            "minus-one",
            "zero",
            "cap-lower",
            "max-lower",
        ],
    )
    async def test_23_num_predict_is_min_of_max_tokens_and_cap(
        self, make_client, max_tokens, configured, expected
    ):
        params = None if configured is None else {"num_predict": configured}

        options = await self.options_for(
            make_client, max_tokens=max_tokens, model_parameters=params
        )

        assert options["num_predict"] == expected

    async def test_24_raw_num_predict_from_model_parameters_is_not_forwarded(
        self, make_client
    ):
        options = await self.options_for(
            make_client, model_parameters={"num_predict": -1}
        )

        assert options["num_predict"] == 8192

    async def test_25_keep_alive_is_top_level_and_other_params_stay_in_options(
        self, make_client
    ):
        client, rec = make_client(model_parameters={"keep_alive": "5m", "top_k": 40})

        await client._generate_response(two_messages())

        body = rec.bodies[0]
        assert body["keep_alive"] == "5m"
        assert "keep_alive" not in body["options"]
        assert body["options"]["top_k"] == 40

    async def test_25b_keep_alive_is_omitted_when_not_configured(self, make_client):
        client, rec = make_client(model_parameters={"top_k": 40})

        await client._generate_response(two_messages())

        assert "keep_alive" not in rec.bodies[0]

    @pytest.mark.parametrize(
        "model_parameters, expected",
        [(None, 0.3), ({"top_k": 40}, 0.3), ({"temperature": 0.7}, 0.7)],
        ids=["no-model-parameters", "config-temperature-used", "model-parameters-win"],
    )
    async def test_26_temperature_precedence(
        self, make_client, model_parameters, expected
    ):
        options = await self.options_for(
            make_client, model_parameters=model_parameters, temperature=0.3
        )

        assert options["temperature"] == expected
