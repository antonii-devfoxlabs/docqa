"""The hosted models DocQA can ask, one per provider. Each provider is
called through its own official SDK, with the key from the environment
variable that SDK reads."""

import os
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from anthropic import Anthropic
from anthropic import omit as anthropic_omit
from openai import omit

from docqa.generate import MODEL, ask_model
from docqa.offline import refuse_hosted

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

# How many times one request is sent before DocQA gives up, the first time
# included. A provider that is busy answers 429 or 503, and its SDK then
# waits a little and sends the request again. Left alone, the three SDKs
# do not agree on how often: Anthropic's and OpenAI's send it 3 times,
# Google's 5 (measured on 29 December 2026 with anthropic 2.23.0, openai
# 3.76.1 and google-genai 3.12.0).
TRIES = 3

# Google's Interactions API and OpenAI's Responses API keep every question
# and answer for later calls unless the request says store=False: 55 days
# on Google's paid tier, at least 30 days at OpenAI (their docs, 29 December
# 2026). DocQA sends each question whole and never reads them back, so it
# asks for nothing to be kept. Their logs against misuse are apart from
# this, and stay.

# A system prompt, a prompt and the most tokens the reply may take, in;
# the reply's text, out.
Hosted = Callable[[str, str, int], str]
# The same, streamed: the reply's text comes piece by piece, as the model
# writes it.
Streamed = Callable[[str, str, int], Iterator[str]]


def anthropic_client() -> Anthropic:
    """Anthropic's SDK, with the key from the environment and DocQA's
    TRIES. The SDK counts the retries, so without the first try."""
    refuse_hosted("anthropic")
    return Anthropic(max_retries=TRIES - 1)


def google_client() -> genai.Client:
    """Google's SDK, the same way. It counts every try."""
    refuse_hosted("google")
    from google import genai
    from google.genai import types

    retry = types.HttpRetryOptions(attempts=TRIES)
    return genai.Client(http_options=types.HttpOptions(retry_options=retry))


def openai_client() -> OpenAI:
    """OpenAI's SDK, the same way. It counts the retries."""
    refuse_hosted("openai")
    from openai import OpenAI

    return OpenAI(max_retries=TRIES - 1)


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
            store=False,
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
            store=False,
        )
        return response.output_text

    return ask


def hosted(provider: str) -> Hosted:
    """How the provider's hosted model is asked: through its own SDK,
    which reads the key from the environment. Each SDK is imported only
    when its provider is asked."""
    if provider == "google":
        return ask_google(google_client())
    if provider == "openai":
        return ask_openai(openai_client())
    return ask_anthropic(anthropic_client())


def stream_anthropic(client: Anthropic) -> Streamed:
    """Claude, streamed: the Messages API's text_delta pieces. The
    stream's own text_stream leaves out the model's thinking."""

    def stream(system: str, prompt: str, tokens: int) -> Iterator[str]:
        with client.messages.stream(
            model=HOSTED["anthropic"],
            max_tokens=tokens,
            system=system or anthropic_omit,
            messages=[{"role": "user", "content": prompt}],
        ) as events:
            yield from events.text_stream

    return stream


def stream_google(client: genai.Client) -> Streamed:
    """Gemini, streamed: the Interactions API's step.delta events whose
    delta is text. The thinking comes in deltas of other types."""

    from google.genai.interactions import Interaction, StepDelta, TextDelta

    def stream(system: str, prompt: str, tokens: int) -> Iterator[str]:
        events = client.interactions.create(
            model=HOSTED["google"],
            system_instruction=system or None,
            input=prompt,
            generation_config={"max_output_tokens": tokens},
            store=False,
            stream=True,
        )
        # The SDK's type says it may return a whole Interaction; with
        # stream=True it returns a stream, which `with` closes.
        if isinstance(events, Interaction):
            raise TypeError("Gemini sent a whole answer, not a stream")
        with events:
            for event in events:
                if isinstance(event, StepDelta) and isinstance(
                    event.delta, TextDelta
                ):
                    yield event.delta.text

    return stream


def stream_openai(client: OpenAI) -> Streamed:
    """GPT, streamed: the Responses API's response.output_text.delta
    events."""

    def stream(system: str, prompt: str, tokens: int) -> Iterator[str]:
        with client.responses.create(
            model=HOSTED["openai"],
            instructions=system or omit,
            input=prompt,
            max_output_tokens=tokens,
            store=False,
            stream=True,
        ) as events:
            for event in events:
                if event.type == "response.output_text.delta":
                    yield event.delta

    return stream


def streamed(provider: str) -> Streamed:
    """How the provider's hosted model is asked for a stream: through its
    own SDK, which reads the key from the environment."""
    if provider == "google":
        return stream_google(google_client())
    if provider == "openai":
        return stream_openai(openai_client())
    return stream_anthropic(anthropic_client())
