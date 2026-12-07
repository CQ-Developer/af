import json
from collections.abc import AsyncIterator
from typing import Any, Literal, NotRequired, TypedDict, override

import httpx

from af.core import (
    AssistantMessage,
    HttpClient,
    HttpClientException,
    SystemMessage,
    Tool,
    UserMessage,
)


class AnthropicUsageDetails(TypedDict):
    thinking_tokens: int


class AnthropicUsage(TypedDict):
    cache_creation_input_tokens: NotRequired[int]
    cache_read_input_tokens: NotRequired[int]
    service_tier: NotRequired[Literal["standard", "priority", "batch"]]
    input_tokens: int
    output_tokens: int
    output_tokens_details: NotRequired[AnthropicUsageDetails]


class AnthropicMessage(TypedDict):
    type: Literal["message"]
    id: str
    content: list[Any]
    model: str
    role: Literal["assistant"]
    stop_reason: NotRequired[
        Literal[
            "end_turn",
            "max_tokens",
            "stop_sequence",
            "tool_use",
            "pause_turn",
            "refusal",
            "model_context_window_exceeded",
        ]
    ]
    stop_sequence: NotRequired[str]
    usage: AnthropicUsage


class AnthropicMessageDelta(TypedDict):
    stop_reason: NotRequired[
        Literal[
            "end_turn",
            "max_tokens",
            "stop_sequence",
            "tool_use",
            "pause_turn",
            "refusal",
            "model_context_window_exceeded",
        ]
    ]
    stop_sequence: NotRequired[str]


class AnthropicThinkingDelta(TypedDict):
    type: Literal["thinking_delta"]
    thinking_delta: str


class AnthropicSignatureDelta(TypedDict):
    type: Literal["signature_delta"]
    signature: str


class AnthropicTextDelta(TypedDict):
    type: Literal["text_delta"]
    text: str


class AnthropicInputJsonDelta(TypedDict):
    type: Literal["input_json_delta"]
    partial_json: str


class AnthropicThinkingBlock(TypedDict):
    type: Literal["thinking"]
    signature: str
    thinking: str


class AnthropicTextBlock(TypedDict):
    type: Literal["text"]
    text: str


class AnthropicToolUseBlock(TypedDict):
    type: Literal["tool_use"]
    id: str
    input: dict[str, Any]
    name: str


class AnthropicErrorDetail(TypedDict):
    type: str
    message: str


class AnthropicPingEvent(TypedDict):
    type: Literal["ping"]


class AnthropicErrorEvent(TypedDict):
    type: Literal["error"]
    error: AnthropicErrorDetail


class AnthropicMessageStartEvent(TypedDict):
    type: Literal["message_start"]
    message: AnthropicMessage


class AnthropicMessageDeltaEvent(TypedDict):
    type: Literal["message_delta"]
    delta: AnthropicMessageDelta
    usage: AnthropicUsage


class AnthropicMessageStopEvent(TypedDict):
    type: Literal["message_stop"]


class AnthropicContentBlockStartEvent(TypedDict):
    type: Literal["content_block_start"]
    content_block: AnthropicThinkingBlock | AnthropicTextBlock | AnthropicToolUseBlock
    index: int


class AnthropicContentBlockDeltaEvent(TypedDict):
    type: Literal["content_block_delta"]
    index: int
    delta: AnthropicThinkingDelta | AnthropicSignatureDelta | AnthropicTextDelta | AnthropicInputJsonDelta


class AnthropicContentBlockStopEvent(TypedDict):
    type: Literal["content_block_stop"]
    index: int


AnthropicStreamingEvent = (
    AnthropicPingEvent
    | AnthropicMessageStartEvent
    | AnthropicMessageDeltaEvent
    | AnthropicMessageStopEvent
    | AnthropicContentBlockStartEvent
    | AnthropicContentBlockDeltaEvent
    | AnthropicContentBlockStopEvent
    | AnthropicErrorEvent
)


class AnthropicHttpClient(HttpClient[AnthropicStreamingEvent]):
    def __init__(self) -> None:
        self.client = httpx.AsyncClient(timeout=30.0)

    @override
    async def streaming(
        self,
        *,
        base_url: str,
        headers: dict[str, str] | None = None,
        api_key: str,
        model: str,
        reasoning_effort: str,
        max_tokens: int,
        system: SystemMessage,
        messages: list[UserMessage | AssistantMessage],
        tools: list[Tool[Any, Any]],
    ) -> AsyncIterator[AnthropicStreamingEvent]:
        async with self.client.stream(
            "POST",
            base_url + "/v1/messages",
            json={
                "model": model,
                "output_config": {"effort": reasoning_effort},
                "max_tokens": max_tokens,
                "system": system["content"],
                "messages": [{k: v for k, v in x.items() if k != "_meta"} for x in messages],
                "stream": True,
            },
            headers={"x-api-key": api_key} | (headers or {}),
        ) as response:
            if response.is_error:
                await response.aread()
                raise HttpClientException(response.status_code, response.text)
            async for chunk in response.aiter_lines():
                if not chunk.startswith("data:"):
                    continue
                yield json.loads(chunk[5:].strip())
