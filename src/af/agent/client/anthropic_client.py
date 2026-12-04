from typing import Any, Literal, TypedDict, override

from af.core import (
    AssistantMessage,
    Base64ImageBlock,
    HttpClient,
    MessageMappingException,
    ReasoningBlock,
    SystemMessage,
    TextBlock,
    Tool,
    ToolCallBlock,
    ToolResultBlock,
    UploadImageBlock,
    UrlImageBlock,
    UserMessage,
)


class AnthropicBase64ImageBlock(TypedDict):
    type: Literal["base64"]
    media_type: Literal["image/jpeg", "image/png", "image/gif", "image/webp"]
    data: str


class AnthropicUrlImageBlock(TypedDict):
    type: Literal["url"]
    url: str


class AnthropicFileBlock(TypedDict):
    type: Literal["file"]
    file_id: str


ImageBlock = Base64ImageBlock | UrlImageBlock | UploadImageBlock
AnthropicImageBlock = AnthropicBase64ImageBlock | AnthropicUrlImageBlock | AnthropicFileBlock


class AnthropicTextBlock(TypedDict):
    type: Literal["text"]
    text: str


class AnthropicToolUseBlock(TypedDict):
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, Any]


class AnthropicToolResultBlock(TypedDict):
    type: Literal["tool_result"]
    tool_use_id: str
    content: list[AnthropicTextBlock | AnthropicImageBlock]


class AnthropicThinkingBlock(TypedDict):
    type: Literal["thinking"]
    thinking: str
    signature: str


UserMessageContent = TextBlock | ImageBlock | ToolResultBlock
AnthropicUserMessageContent = AnthropicTextBlock | AnthropicImageBlock | AnthropicToolResultBlock


class AnthropicUserMessage(TypedDict):
    role: Literal["user"]
    content: list[AnthropicUserMessageContent]


AssistantMessageContent = TextBlock | ReasoningBlock | ToolCallBlock
AnthropicAssistantMessageContent = AnthropicTextBlock | AnthropicThinkingBlock | AnthropicToolUseBlock


class AnthropicAssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: list[AnthropicAssistantMessageContent]


class AnthropicBlockMapper:
    def map_text_block(self, block: TextBlock) -> AnthropicTextBlock:
        return {
            "type": "text",
            "text": block["text"],
        }

    def map_reasoning_block(self, block: ReasoningBlock) -> AnthropicThinkingBlock:
        if "signature" not in block:
            raise MessageMappingException("missing signature in thinking block.")
        return {
            "type": "thinking",
            "thinking": block["reasoning"],
            "signature": block["signature"],
        }

    def map_base64_image_block(self, block: Base64ImageBlock) -> AnthropicBase64ImageBlock:
        return {
            "type": "base64",
            "media_type": block["media_type"],
            "data": block["data"],
        }

    def map_url_image_block(self, block: UrlImageBlock) -> AnthropicUrlImageBlock:
        return {
            "type": "url",
            "url": block["url"],
        }

    def map_upload_image_block(self, block: UploadImageBlock) -> AnthropicFileBlock:
        return {
            "type": "file",
            "file_id": block["upload_id"],
        }

    def map_tool_call_block(self, block: ToolCallBlock) -> AnthropicToolUseBlock:
        return {
            "type": "tool_use",
            "id": block["call_id"],
            "name": block["tool_name"],
            "input": block["arguments"],
        }

    def _map_tool_result_block(self, block: TextBlock | ImageBlock) -> AnthropicTextBlock | AnthropicImageBlock:
        match block["type"]:
            case "text":
                return self.map_text_block(block)
            case "base64_image":
                return self.map_base64_image_block(block)
            case "url_image":
                return self.map_url_image_block(block)
            case "upload_image":
                return self.map_upload_image_block(block)

    def map_tool_result_block(self, block: ToolResultBlock) -> AnthropicToolResultBlock:
        return {
            "type": "tool_result",
            "tool_use_id": block["call_id"],
            "content": [self._map_tool_result_block(x) for x in block["result"]],
        }


class AnthropicMessageMapper:
    def __init__(self) -> None:
        self._mapper = AnthropicBlockMapper()

    def _map_user_message(self, content: UserMessageContent) -> AnthropicUserMessageContent:
        match content["type"]:
            case "tool_result":
                return self._mapper.map_tool_result_block(content)
            case "text":
                return self._mapper.map_text_block(content)
            case "base64_image":
                return self._mapper.map_base64_image_block(content)
            case "url_image":
                return self._mapper.map_url_image_block(content)
            case "upload_image":
                return self._mapper.map_upload_image_block(content)

    def map_user_message(self, message: UserMessage) -> AnthropicUserMessage:
        return {
            "role": "user",
            "content": [self._map_user_message(x) for x in message["content"]],
        }

    def _map_assistant_message(self, content: AssistantMessageContent) -> AnthropicAssistantMessageContent:
        match content["type"]:
            case "tool_call":
                return self._mapper.map_tool_call_block(content)
            case "reasoning":
                return self._mapper.map_reasoning_block(content)
            case "text":
                return self._mapper.map_text_block(content)

    def map_assistant_message(self, message: AssistantMessage) -> AnthropicAssistantMessage:
        return {
            "role": "assistant",
            "content": [self._map_assistant_message(x) for x in message["content"]],
        }


class AnthropicUseage(TypedDict):
    pass


class AnthropicMessage(TypedDict):
    id: str
    type: Literal["message"]
    role: Literal["assistant"]
    model: str
    content: list
    # "usage": {
    #     "input_tokens": 240,
    #     "cache_creation_input_tokens": 0,
    #     "cache_read_input_tokens": 0,
    #     "output_tokens": 0,
    #     "service_tier": "standard"
    # }


class AnthropicMessageStartEvent(TypedDict):
    type: Literal["message_start"]
    message: AnthropicMessage


class AnthropicClient(HttpClient[str]):
    def __init__(self) -> None:
        self.mapper = AnthropicMessageMapper()

    @override
    def streaming(
        self,
        base_url: str,
        model: str,
        reasoning_effort: str,
        system: None | str | SystemMessage,
        messages: list[UserMessage | AssistantMessage],
        tools: list[Tool[Any, Any]],
    ) -> str:
        return ""
