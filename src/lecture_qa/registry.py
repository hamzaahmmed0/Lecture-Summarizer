"""Tiny name -> implementation registries, so configs can swap stages by name."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Registry:
    """Maps a short name (e.g. "textrank") to a function implementing a stage."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: `@SUMMARIZERS.register("textrank")`."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            if name in self._items:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self._items[name] = fn
            return fn

        return decorator

    def get(self, name: str) -> Callable[..., Any]:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(
                f"Unknown {self.kind} '{name}'. Available: {sorted(self._items)}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._items)


SEGMENTERS = Registry("segmenter")
SUMMARIZERS = Registry("summarizer")
RETRIEVERS = Registry("retriever")
