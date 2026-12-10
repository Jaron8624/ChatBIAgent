"""Offline ReAct model replay. Tool execution still uses the real tool registry."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence

from .models import content_hash


class ReplayMismatch(RuntimeError):
    """The recorded and actual model call sequences do not agree."""


@dataclass(frozen=True)
class ModelFrame:
    request_hash: str
    response: str = ""
    timeout: bool = False


class RecordingModel:
    """Opt-in recorder. Keep frames in memory until a reviewer exports a fixture."""

    def __init__(self, model):
        self._model = model
        self.frames: list[ModelFrame] = []

    async def ainvoke(self, messages):
        digest = content_hash(messages)
        try:
            response = await self._model.ainvoke(messages)
        except TimeoutError:
            self.frames.append(ModelFrame(digest, timeout=True))
            raise
        if not isinstance(response.content, str):
            raise TypeError("ReAct model replay requires a text response")
        self.frames.append(ModelFrame(digest, response.content))
        return response


class ReplayModel:
    """One independent cursor per run. Bind each response to the exact prompt."""

    def __init__(self, frames: Sequence[ModelFrame]):
        self._frames = tuple(frames)
        self._position = 0
        self._mismatch: str | None = None

    async def ainvoke(self, messages):
        index = self._position
        if self._mismatch:
            raise ReplayMismatch(self._mismatch)
        if index == len(self._frames):
            self._mismatch = f"unexpected model call at position {index + 1}"
        elif self._frames[index].request_hash != content_hash(messages):
            self._mismatch = f"model input changed at position {index + 1}"
        if self._mismatch:
            raise ReplayMismatch(self._mismatch)
        frame = self._frames[index]
        self._position += 1
        if frame.timeout:
            raise TimeoutError("recorded model timeout")
        return SimpleNamespace(content=frame.response)

    def verify_complete(self) -> None:
        if self._mismatch:
            raise ReplayMismatch(self._mismatch)
        if self._position != len(self._frames):
            raise ReplayMismatch(f"{len(self._frames) - self._position} recorded model calls were not used")
