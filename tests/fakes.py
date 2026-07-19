"""Offline test doubles: a scripted LLM and a query-recording index wrapper."""

from pydantic import BaseModel


class ScriptedLLM:
    """Returns pre-queued schema objects in order; records every call."""

    def __init__(self, outputs: list[BaseModel]):
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    def structured(self, *, system: str, user: str, schema, max_tokens: int = 1200):
        self.calls.append({"system": system, "user": user, "schema": schema.__name__})
        if not self.outputs:
            raise AssertionError(f"ScriptedLLM exhausted; unexpected call for {schema.__name__}")
        out = self.outputs.pop(0)
        assert isinstance(out, schema), f"expected {schema.__name__}, scripted {type(out).__name__}"
        return out


class RecordingIndex:
    """Delegates to a real HybridIndex but records the queries it receives."""

    def __init__(self, inner):
        self.inner = inner
        self.queries: list[str] = []
        self.by_id = inner.by_id

    def search(self, query: str, top_k=None):
        self.queries.append(query)
        return self.inner.search(query, top_k)
