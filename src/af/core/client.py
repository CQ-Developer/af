from abc import ABC, abstractmethod
from typing import Any

from .session import AssistantMessage, SystemMessage, UserMessage
from .tool import Tool


class HttpClient[R](ABC):
    @abstractmethod
    def streaming(
        self,
        base_url: str,
        model: str,
        reasoning_effort: str,
        system: None | str | SystemMessage,
        messages: list[UserMessage | AssistantMessage],
        tools: list[Tool[Any, Any]],
    ) -> R: ...
