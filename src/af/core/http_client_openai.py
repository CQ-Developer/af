import json
from collections.abc import AsyncIterator
from typing import Any, Literal, NotRequired, TypedDict

import httpx

from af.core.http_client import HttpRequestException


class ImageUrl(TypedDict):
    url: str
    detail: NotRequired[
        Literal[
            "default",
            "auto",
            "low",
            "high",
            "original",
        ]
    ]


class FilePart(TypedDict):
    type: Literal["file"]
    file_id: str


class TextPart(TypedDict):
    type: Literal["text"]
    text: str


class ImagePart(TypedDict):
    type: Literal["image_url"]
    image_url: ImageUrl


class SystemMessage(TypedDict):
    role: Literal["systme"]
    content: str


class UserMessage(TypedDict):
    role: Literal["role"]
    content: list[TextPart | ImagePart | FilePart]


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: str
    reasoning_content: str


class ToolMessage:
    role: Literal["tool"]
    tool_call_id: str
    content: list[TextPart | ImagePart | FilePart]


class FunctionToolConfig(TypedDict):
    name: str
    description: str
    parameters: dict[Any, Any]


class ToolConfig(TypedDict):
    type: Literal["function"]
    function: FunctionToolConfig


class FunctionToolChoiceConfig(TypedDict):
    name: str


class ToolChoiceConfig(TypedDict):
    type: Literal["function"]
    function: FunctionToolChoiceConfig


class Function(TypedDict):
    name: NotRequired[str]
    arguments: str


class ToolCall(TypedDict):
    index: int
    id: NotRequired[str]
    type: NotRequired[Literal["function"]]
    function: Function


class ChoiceDelta(TypedDict):
    role: NotRequired[Literal["assistant"]]
    content: NotRequired[str]
    reasoning_content: NotRequired[str]
    tool_calls: NotRequired[Any]


class Choice(TypedDict):
    index: int
    delta: Any
    finish_reason: Literal[
        "stop",
        "length",
        "tool_calls",
        "content_filter",
        "insufficient_system_resource",
        "aborted",
    ]


class CompletionTokensDetails(TypedDict):
    reasoning_tokens: NotRequired[int]
    text_tokens: NotRequired[int]
    audio_tokens: NotRequired[int]


class PromptTokensDetails(TypedDict):
    audio_tokens: NotRequired[int]
    cache_write_tokens: NotRequired[int]
    cached_tokens: NotRequired[int]
    image_tokens: NotRequired[int]
    text_tokens: NotRequired[int]


class Usage(TypedDict):
    completion_tokens: int
    prompt_tokens: int
    total_tokens: int
    completion_tokens_details: CompletionTokensDetails
    prompt_tokens_details: PromptTokensDetails


class ChunkEvent(TypedDict):
    id: str
    object: Literal["chat.completion.chunk"]
    created: int
    model: str
    choices: list[Choice]
    usage: Usage | None


class OpenAIHttpClient:
    def __init__(self) -> None:
        self.client = httpx.AsyncClient(timeout=30.0)

    async def streaming(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[SystemMessage | UserMessage | AssistantMessage | ToolMessage],
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[ToolConfig] | None = None,
        tool_choice: Literal["none", "auto", "required"] | ToolChoiceConfig | None = None,
    ) -> AsyncIterator[ChunkEvent]:
        request_body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if reasoning_effort is not None:
            request_body["reasoning_effort"] = reasoning_effort
        if max_tokens is not None:
            request_body["max_tokens"] = max_tokens
        if temperature is not None:
            request_body["temperature"] = temperature
        if tools is not None:
            request_body["tools"] = tools
        if tool_choice is not None:
            request_body["tool_choice"] = tool_choice
        async with self.client.stream(
            "POST",
            base_url + "/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=request_body,
        ) as response:
            if response.is_error:
                await response.aread()
                raise HttpRequestException(response.status_code, response.text)
            async for chunk in response.aiter_lines():
                if not chunk.startswith("data:"):
                    continue
                event = chunk[5:].strip()
                if event == "[DONE]":
                    return
                yield json.loads(event)
