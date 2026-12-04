from abc import ABC, abstractmethod
from typing import Any, Literal, NotRequired, TypedDict


class FileSource(TypedDict):
    type: Literal["file"]
    file_id: str


class UrlImageSource(TypedDict):
    type: Literal["url"]
    url: str


class Base64ImageSource(TypedDict):
    type: Literal["base64"]
    media_type: Literal["image/jpeg", "image/png", "image/gif", "image/webp"]
    data: str


class ImageBlock(TypedDict):
    type: Literal["image"]
    source: FileSource | UrlImageSource | Base64ImageSource


class TextDcumentSource(TypedDict):
    type: Literal["text"]
    media_type: Literal["text/plain"]
    data: str


class DocumentBlock(TypedDict):
    type: Literal["document"]
    source: FileSource | TextDcumentSource


class TextBlock(TypedDict):
    type: Literal["text"]
    text: str


class ThinkingBlock(TypedDict):
    type: Literal["thinking"]
    thinking: str
    signature: NotRequired[str]


class ToolUseBlock(TypedDict):
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, Any]


class ToolResultBlock(TypedDict):
    type: Literal["tool_result"]
    tool_use_id: str
    result: list[TextBlock | ImageBlock]


class MessageMetadata(TypedDict):
    id: str
    pid: str
    timestamp: int


class SystemMessage(TypedDict):
    _meta: MessageMetadata
    role: Literal["system"]
    content: list[TextBlock]


class UserMessage(TypedDict):
    _meta: MessageMetadata
    role: Literal["user"]
    content: list[TextBlock | ImageBlock | DocumentBlock | ToolResultBlock]


class AssistantMessage(TypedDict):
    _meta: MessageMetadata
    role: Literal["assistant"]
    content: list[TextBlock | ThinkingBlock | ToolUseBlock]


Message = SystemMessage | UserMessage | AssistantMessage


class MessageTreeNode(TypedDict):
    data: Message
    sub_nodes: list[MessageTreeNode]


class Session(ABC):
    @abstractmethod
    async def load_tree(self) -> MessageTreeNode: ...

    @abstractmethod
    async def expand_context(self, message: Message) -> list[Message]: ...

    @abstractmethod
    async def append_message(self, message: Message) -> None: ...


class SessionManager(ABC):
    @abstractmethod
    async def list_sessions(self) -> list[Session]: ...

    @abstractmethod
    async def create_session(self) -> Session: ...

    @abstractmethod
    async def delete_session(self, session: Session) -> None: ...

    @abstractmethod
    async def fork_session(self, session: Session) -> Session: ...


class MessageMappingException(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)
