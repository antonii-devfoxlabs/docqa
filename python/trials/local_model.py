"""An open-weight model of DocQA's in the place LlamaIndex has for one."""

from typing import Any

from llama_index.core.llms import (
    CompletionResponse,
    CompletionResponseGen,
    CustomLLM,
    LLMMetadata,
)
from pydantic import PrivateAttr

from docqa.context import Generator, reply
from docqa.generate import LOCAL_MODEL, LOCAL_TOKENS
from docqa.rewrite import load_rewriter


class LocalModel(CustomLLM):
    """Answers with DocQA's local model. LlamaIndex calls complete with a
    finished prompt, and never asks where the answer comes from."""

    name: str = LOCAL_MODEL
    _generator: Generator | None = PrivateAttr(default=None)

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name=self.name)

    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        if self._generator is None:
            # On a Mac it runs on the graphics part. bfloat16 takes half
            # the memory of float32.
            self._generator = load_rewriter(self.name, "bfloat16")
        return CompletionResponse(
            text=reply(self._generator, prompt, LOCAL_TOKENS)
        )

    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        """The interface asks for this one too: here, the whole answer as
        one piece."""
        yield self.complete(prompt)
