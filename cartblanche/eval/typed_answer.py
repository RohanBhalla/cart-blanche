"""E8 on the demo page: who answers the agent's clarifying question.

TypedAnswerStore is a TaskStore that supports both answer modes:

  typed      the person types the shopper's answer on the page. With no answer yet, the run stops at the
             question (the page shows it and asks for an answer); with an answer, the agent carries on with it
  simulated  the simulated shopper answers from the task's hidden profile, exactly as in our runs
             (TaskStore.ask_shopper -> env/simulated_user.py), so the decision matches the measured E8

Either way `asked` records the question, so the page can show it."""

from __future__ import annotations

from typing import Any

from cartblanche.env.store import TaskStore


class NeedAnswer(Exception):
    """The agent asked a clarifying question and no answer was typed yet."""


class TypedAnswerStore(TaskStore):
    simulate: bool = False  # True: the simulated shopper answers, as in the experiment
    typed: str | None = None  # the answer typed on the page, if any
    asked: str | None = None  # the question the agent asked, if it asked one

    def ask_shopper(self, question: str, llm: Any) -> dict:
        self.asked = question
        if self.simulate:
            return super().ask_shopper(question, llm)
        if self.typed is None:
            raise NeedAnswer(question)
        return {"answer": self.typed}
