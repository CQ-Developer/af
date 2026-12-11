import json
from collections.abc import AsyncIterator
from typing import Any, Literal, NotRequired, TypedDict

import httpx

from .http_client import HttpRequestException, HttpStreamException


class UploadFileSource(TypedDict):
    type: Literal["file"]
    file_id: str


class TextDocumentSource(TypedDict):
    type: Literal["text"]
    media_type: Literal["text/plain"]
    data: str


class Base64ImageSource(TypedDict):
    type: Literal["base64"]
    media_type: Literal["image/jpeg", "image/png", "image/gif", "image/webp"]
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


class MessageStartEvent(TypedDict):
    type: Literal["message_start"]
    message: Any


class MessageDeltaEvent(TypedDict):
    type: Literal["message_delta"]
    delta: Any
    usage: Any


class MessageStopEvent(TypedDict):
    type: Literal["message_stop"]


class ContentBlockStartEvent(TypedDict):
    type: Literal["content_block_start"]
    content_block: Any
    index: int


class ContentBlockDeltaEvent(TypedDict):
    type: Literal["content_block_delta"]
    delta: Any
    index: int


class ContentBlockStopEvent(TypedDict):
    type: Literal["content_block_stop"]
    index: int


# class PingEvent(TypedDict):
#     type: Literal["ping"]


# class ErrorDetail(TypedDict):
#     type: str
#     message: str
#
#
# class ErrorEvent(TypedDict):
#     type: Literal["error"]
#     error: ErrorDetail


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
                event = json.loads(chunk[5:].strip())
                event_type = event["type"]
                if event_type == "ping":
                    continue
                if event_type == "error":
                    raise HttpStreamException(json.dumps(event["error"]))
                yield event
