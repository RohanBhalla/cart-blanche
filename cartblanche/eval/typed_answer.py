"""E8 on the demo page: the person types the shopper's answer instead of the simulated shopper.

TypedAnswerStore is a TaskStore whose shopper answers come from the page. With no answer yet, the run stops
at the question (the page shows it and asks for an answer); with an answer, the agent carries on with it."""

from __future__ import annotations

from typing import Any

from cartblanche.env.store import TaskStore


class NeedAnswer(Exception):
    """The agent asked a clarifying question and no answer was typed yet."""


class TypedAnswerStore(TaskStore):
    typed: str | None = None  # the answer typed on the page, if any
    asked: str | None = None  # the question the agent asked, if it asked one

    def ask_shopper(self, question: str, llm: Any) -> dict:
        self.asked = question
        if self.typed is None:
            raise NeedAnswer(question)
        return {"answer": self.typed}
