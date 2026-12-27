"""The hosted models DocQA can ask, one per provider. Each provider is
called through its own official SDK, with the key from the environment
variable that SDK reads."""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from anthropic import Anthropic
from openai import omit

from docqa.generate import MODEL, ask_model

if TYPE_CHECKING:
    from google import genai
    from openai import OpenAI

# One small, low-priced model per provider, from each provider's own
# models page on 24 December 2026. Providers rename and retire models:
# check the page before you rely on a name here.
HOSTED = {
    "anthropic": MODEL,
    "google": "gemini-3.5-flash-lite",
    "openai": "gpt-6-luna",
}
PROVIDERS = tuple(HOSTED)
# The environment variable each SDK reads its key from. Google's SDK
# also reads GOOGLE_API_KEY, and uses it when both are set.
KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}

# A system prompt, a prompt and the most tokens the reply may take, in;
# the reply's text, out.
Hosted = Callable[[str, str, int], str]


def has_key(provider: str) -> bool:
    """Whether a key for the provider is set in the environment."""
    names = [KEYS[provider]]
    if provider == "google":
        names.append("GOOGLE_API_KEY")
    return any(os.environ.get(name, "").strip() for name in names)


def ask_anthropic(client: Anthropic) -> Hosted:
    """Claude through Anthropic's SDK: the Messages API."""

    def ask(system: str, prompt: str, tokens: int) -> str:
        return ask_model(client, prompt, tokens, system)

    return ask


def ask_google(client: genai.Client) -> Hosted:
    """Gemini through Google's SDK: the Interactions API. Its reply text
    leaves out the model's thinking."""
    from google.genai.interactions import Interaction

    def ask(system: str, prompt: str, tokens: int) -> str:
        interaction = client.interactions.create(
            model=HOSTED["google"],
            system_instruction=system or None,
            input=prompt,
            generation_config={"max_output_tokens": tokens},
            stream=False,
        )
        # Without stream=True the SDK returns one whole Interaction; the
        # check tells the type checker so.
        assert isinstance(interaction, Interaction)
        return interaction.output_text or ""

    return ask


def ask_openai(client: OpenAI) -> Hosted:
    """GPT through OpenAI's SDK: the Responses API."""

    def ask(system: str, prompt: str, tokens: int) -> str:
        response = client.responses.create(
            model=HOSTED["openai"],
            instructions=system or omit,
            input=prompt,
            max_output_tokens=tokens,
        )
        return response.output_text

    return ask


def hosted(provider: str) -> Hosted:
    """How the provider's hosted model is asked: through its own SDK,
    which reads the key from the environment. Each SDK is imported only
    when its provider is asked."""
    if provider == "google":
        from google import genai

        return ask_google(genai.Client())
    if provider == "openai":
        from openai import OpenAI

        return ask_openai(OpenAI())
    return ask_anthropic(Anthropic())
