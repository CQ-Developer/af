from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from .session import AssistantMessage, SystemMessage, UserMessage
from .tool import Tool


class HttpClient[R](ABC):
    @abstractmethod
    def streaming(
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
    ) -> AsyncIterator[R]: ...


class HttpClientException(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(message)
