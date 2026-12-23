"""A tiny state machine: each state is a handler that does work and returns the next state."""
from __future__ import annotations

from typing import Callable


class StateMachine:
    def __init__(self, start: str, end: str = "DONE", max_steps: int = 20):
        self.start, self.end, self.max_steps = start, end, max_steps
        self.handlers: dict[str, Callable] = {}
        self.transitions: dict[str, list[str]] = {}  # documentation only, shown by describe()

    def state(self, name: str, goes_to: list[str]):
        """Decorator that registers a handler and the states it may move to."""
        def register(func: Callable) -> Callable:
            self.handlers[name] = func
            self.transitions[name] = goes_to
            return func
        return register

    def run(self, ctx):
        current = self.start
        for _ in range(self.max_steps):
            if current == self.end:
                ctx.states.append(self.end)
                return ctx
            ctx.states.append(current)
            nxt = self.handlers[current](ctx)
            if nxt != self.end and nxt not in self.transitions[current]:
                raise RuntimeError(f"Illegal transition {current} -> {nxt}")
            current = nxt
        raise RuntimeError("State machine exceeded max_steps")

    def describe(self) -> str:
        return "\n".join(f"{s:<14} -> {', '.join(t)}" for s, t in self.transitions.items())
