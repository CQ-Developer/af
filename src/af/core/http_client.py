from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


class HttpRequestException(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(message)


class HttpStreamException(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)
