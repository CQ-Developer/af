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
    content: list[TextBlock | ImageBlock]
    is_error: NotRequired[bool]


class MessageMetadata(TypedDict):
    id: str
    pid: str | None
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


class SessionMetadata(TypedDict):
    id: str
    name: str
    last_access_time: int


class MessageTreeNode(TypedDict):
    data: Message
    subs: list[MessageTreeNode]


class Session:
    def __init__(self, messages: list[Message]) -> None:
        self.id = id
        self.messages = messages

    def load_tree(self) -> list[MessageTreeNode]:
        nodes: dict[str, MessageTreeNode] = {x["_meta"]["id"]: {"data": x, "subs": []} for x in self.messages}
        roots: list[MessageTreeNode] = []
        for x in self.messages:
            id = x["_meta"]["id"]
            pid = x["_meta"]["pid"]
            node = nodes[id]
            if pid is None:
                roots.append(node)
            else:
                nodes[pid]["subs"].append(node)
        return roots

    def expand_context(self, message: Message) -> list[Message]:
        messages = {x["_meta"]["id"]: x for x in self.messages}
        chain = [message]
        pid = message["_meta"]["pid"]
        while pid:
            p = messages[pid]
            chain.append(p)
            pid = p["_meta"]["pid"]
        chain.reverse()
        return chain

    def append_message(self, message: Message) -> None:
        self.messages.append(message)


class MessageStore(ABC):
    @abstractmethod
    async def load_messages(self, id: str) -> list[Message]: ...

    @abstractmethod
    async def append_message(self, id: str, message: Message): ...


class SessionManager(ABC):
    @abstractmethod
    async def list_sessions(self) -> list[SessionMetadata]: ...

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
