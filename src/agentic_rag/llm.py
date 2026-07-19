"""Thin structured-output wrapper over the Anthropic SDK.

Every agent step is one ``messages.parse`` call validated against a Pydantic
schema. The client is injectable so the whole agent is testable offline.
"""

from pydantic import BaseModel

from .config import Config


class LLM:
    def __init__(self, config: Config | None = None, client=None):
        self.config = config or Config()
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def structured(self, *, system: str, user: str, schema: type[BaseModel],
                   max_tokens: int = 1200) -> BaseModel:
        response = self.client.messages.parse(
            model=self.config.model,
            max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        parsed = response.parsed_output
        if parsed is None:
            raise ValueError(f"model returned no parseable {schema.__name__} "
                             f"(stop_reason={response.stop_reason})")
        return parsed
