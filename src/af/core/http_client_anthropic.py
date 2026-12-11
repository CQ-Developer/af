import json
from collections.abc import AsyncIterator
from typing import Any, Literal, NotRequired, TypedDict

import httpx

from .errors import HttpRequestException


class UploadFileSource(TypedDict):
    type: Literal["file"]
    file_id: str


class TextDocumentSource(TypedDict):
    type: Literal["text"]
    media_type: Literal["text/plain"]
    data: str


class Base64ImageSource(TypedDict):
    type: Literal["base64"]
    media_type: Literal[
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
    ]
    data: str


class UrlImageSource(TypedDict):
    type: Literal["url"]
    url: str


class ThinkingBlock(TypedDict):
    type: Literal["thinking"]
    thinking: str
    signature: str


class TextBlock(TypedDict):
    type: Literal["text"]
    text: str


class ImageBlock(TypedDict):
    type: Literal["image"]
    source: Base64ImageSource | UrlImageSource | UploadFileSource


class DocumentBlock(TypedDict):
    type: Literal["document"]
    source: UploadFileSource | TextDocumentSource


class ToolUseBlock(TypedDict):
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[Any, Any]


class ToolResultBlock(TypedDict):
    type: Literal["tool_result"]
    tool_use_id: str
    content: list[TextBlock | ImageBlock]
    is_error: bool


class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[TextBlock | ImageBlock | DocumentBlock | ToolResultBlock]


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: list[ThinkingBlock | TextBlock | ToolUseBlock]


class EnabledThinkingConfig(TypedDict):
    type: Literal["enabled"]
    budget_tokens: int


class DisabledThinkingConfig(TypedDict):
    type: Literal["disabled"]


class AdaptiveThinkingConfig(TypedDict):
    type: Literal["adaptive"]


class OutputConfig(TypedDict):
    effort: str


class ToolConfig(TypedDict):
    name: str
    description: str
    input_schema: dict[Any, Any]
    defer_loading: NotRequired[bool]


class AutoToolChoiceConfig(TypedDict):
    type: Literal["auto"]
    disable_parallel_tool_use: NotRequired[bool]


class AnyToolChoiceConfig(TypedDict):
    type: Literal["any"]
    disable_parallel_tool_use: NotRequired[bool]


class NamedToolChoiceConfig(TypedDict):
    type: Literal["tool"]
    name: str
    disable_parallel_tool_use: NotRequired[bool]


class NoneToolChoiceConfig(TypedDict):
    type: Literal["none"]


class OutputTokensDetails(TypedDict):
    thinking_tokens: int


class Usage(TypedDict):
    input_tokens: int
    output_tokens: int
    output_tokens_details: NotRequired[OutputTokensDetails]
    cache_creation_input_tokens: NotRequired[int]
    cache_read_input_tokens: NotRequired[int]
    service_tier: NotRequired[
        Literal[
            "standard",
            "priority",
            "batch",
        ]
    ]


class Message(TypedDict):
    type: Literal["message"]
    id: str
    content: list[Any]
    model: str
    role: Literal["assistant"]
    stop_reason: (
        Literal[
            "end_turn",
            "max_tokens",
            "stop_sequence",
            "tool_use",
            "pause_turn",
            "compaction",
            "refusal",
            "model_context_window_exceeded",
        ]
        | None
    )
    stop_sequence: str | None
    usage: Usage


class MessageDelta(TypedDict):
    stop_reason: Literal[
        "end_turn",
        "max_tokens",
        "stop_sequence",
        "tool_use",
        "pause_turn",
        "compaction",
        "refusal",
        "model_context_window_exceeded",
    ]
    stop_sequence: str | None


class TextDelta(TypedDict):
    type: Literal["text_delta"]
    text: str


class ThinkingDelta(TypedDict):
    type: Literal["thinking_delta"]
    thinking: str


class SignatureDelta(TypedDict):
    type: Literal["signature_delta"]
    signature: str


class InputJsonDelta(TypedDict):
    type: Literal["input_json_delta"]
    partial_json: str


class CitationWebSearchResultLocation(TypedDict):
    type: Literal["web_search_result_location"]
    url: str
    title: str | None
    encrypted_index: str
    cited_text: str


class CitationsDelta(TypedDict):
    type: Literal["citations_delta"]
    citation: CitationWebSearchResultLocation


class MessageStartEvent(TypedDict):
    type: Literal["message_start"]
    message: Message


class MessageDeltaEvent(TypedDict):
    type: Literal["message_delta"]
    delta: MessageDelta
    usage: Usage


class MessageStopEvent(TypedDict):
    type: Literal["message_stop"]


class ContentBlockStartEvent(TypedDict):
    type: Literal["content_block_start"]
    content_block: TextBlock | ThinkingBlock | ToolUseBlock
    index: int


class ContentBlockDeltaEvent(TypedDict):
    type: Literal["content_block_delta"]
    delta: TextDelta | ThinkingDelta | SignatureDelta | InputJsonDelta | CitationsDelta
    index: int


class ContentBlockStopEvent(TypedDict):
    type: Literal["content_block_stop"]
    index: int


class ErrorDetail(TypedDict):
    type: str
    message: str


class ErrorEvent(TypedDict):
    type: Literal["error"]
    error: ErrorDetail


class PingEvent(TypedDict):
    type: Literal["ping"]


class AnthropicHttpClient:
    def __init__(self) -> None:
        self.client = httpx.AsyncClient(timeout=30.0)

    async def streaming(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[UserMessage | AssistantMessage],
        system: list[TextBlock] | None = None,
        max_tokens: int | None = None,
        thinking: EnabledThinkingConfig | DisabledThinkingConfig | AdaptiveThinkingConfig | None = None,
        output_config: OutputConfig | None = None,
        tools: list[ToolConfig] | None = None,
        tool_choice: AutoToolChoiceConfig
        | AnyToolChoiceConfig
        | NamedToolChoiceConfig
        | NoneToolChoiceConfig
        | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[
        MessageStartEvent
        | MessageDeltaEvent
        | MessageStopEvent
        | ContentBlockStartEvent
        | ContentBlockDeltaEvent
        | ContentBlockStopEvent
        | ErrorEvent
    ]:
        request_body = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if system is not None:
            request_body["system"] = system
        if max_tokens is not None:
            request_body["max_tokens"] = max_tokens
        if thinking is not None:
            request_body["thinking"] = thinking
        if output_config is not None:
            request_body["output_config"] = output_config
        if tools is not None:
            request_body["tools"] = tools
        if tool_choice is not None:
            request_body["tool_choice"] = tool_choice
        if temperature is not None:
            request_body["temperature"] = temperature
        async with self.client.stream(
            "POST",
            base_url + "/v1/messages",
            headers={"Authorization": f"Bearer {api_key}"},
            json=request_body,
        ) as response:
            if response.is_error:
                await response.aread()
                raise HttpRequestException(response.status_code, response.text)
            async for chunk in response.aiter_lines():
                if not chunk.startswith("data:"):
                    continue
                yield json.loads(chunk[5:].strip())
