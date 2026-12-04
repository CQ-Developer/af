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


class OutputTokensDetails(TypedDict):
    thinking_tokens: int


class Usage(TypedDict):
    cache_creation_input_tokens: NotRequired[int]
    cache_read_input_tokens: NotRequired[int]
    service_tier: NotRequired[Literal["standard", "priority", "batch"]]
    input_tokens: int
    output_tokens: int
    output_tokens_details: NotRequired[OutputTokensDetails]


class Message(TypedDict):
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
    usage: Usage


class Delta(TypedDict):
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


class ThinkingDelta(TypedDict):
    type: Literal["thinking_delta"]
    thinking_delta: str


class SignatureDelta(TypedDict):
    type: Literal["signature_delta"]
    signature: str


class TextDelta(TypedDict):
    type: Literal["text_delta"]
    text: str


class InputJsonDelta(TypedDict):
    type: Literal["input_json_delta"]
    partial_json: str


class ThinkingBlock(TypedDict):
    type: Literal["thinking"]
    signature: str
    think: str


class TextBlock(TypedDict):
    type: Literal["text"]
    text: str


class ToolUseBlock(TypedDict):
    type: Literal["tool_use"]
    id: str
    input: dict[str, Any]
    name: str


class MessageStartEvent(TypedDict):
    type: Literal["message_start"]
    message: Message


class MessageDeltaEvent(TypedDict):
    type: Literal["message_delta"]
    delta: Delta
    usage: Usage


class MessageEndEvent(TypedDict):
    type: Literal["message_end"]


class ContentBlockStartEvent(TypedDict):
    type: Literal["content_block_start"]
    content_block: ThinkingBlock | TextBlock | ToolUseBlock
    index: int


class ContentBlockDeltaEvent(TypedDict):
    type: Literal["content_block_delta"]
    index: int
    delta: ThinkingDelta | SignatureDelta | TextDelta | InputJsonDelta


class ContentBlockStopEvent(TypedDict):
    type: Literal["content_block_stop"]
    index: int


class AnthropicHttpClient(
    HttpClient[
        MessageStartEvent | MessageDeltaEvent | MessageEndEvent | ContentBlockStartEvent | ContentBlockDeltaEvent
    ]
):
    def __init__(self) -> None:
        self.client = httpx.AsyncClient(timeout=30.0)

    @override
    async def streaming(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        reasoning_effort: str,
        max_tokens: int,
        system: SystemMessage,
        messages: list[UserMessage | AssistantMessage],
        tools: list[Tool[Any, Any]],
    ) -> AsyncIterator[Any]:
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
            headers={"x-api-key": api_key},
        ) as response:
            if response.is_error:
                await response.aread()
                raise HttpClientException(response.status_code, response.text)
            async for chunk in response.aiter_lines():
                if not chunk.startswith("data:"):
                    continue
                yield json.loads(chunk[5:].strip())
