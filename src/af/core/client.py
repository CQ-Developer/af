from abc import ABC, abstractmethod
from collections.abc import AsyncIterable
from typing import Any

from .session import AssistantMessage, SystemMessage, UserMessage
from .tool import Tool


class HttpClient(ABC):
    @abstractmethod
    def streaming(
        self,
        *,
        base_url: str,
        model: str,
        reasoning_effort: str,
        system: SystemMessage,
        messages: list[UserMessage | AssistantMessage],
        tools: list[Tool[Any, Any]],
    ) -> AsyncIterable[AssistantMessage]: ...
