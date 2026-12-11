from typing import Any, TypedDict


class Message(TypedDict):
    pid: str | None
    id: str
    message: dict[Any, Any]


class MessageTree(TypedDict):
    node: Message
    subs: list[MessageTree]
