from anthropic import Anthropic

from docqa.ingest import Passage

MODEL = "claude-haiku-5-5"
INSTRUCTION = (
    "Answer the question from the passages below. After each fact, write"
    " the number of its passage, such as [1]. Each passage gives the day"
    " its document last changed: if two passages disagree, follow the"
    " one with the later date. If the passages do not answer the"
    " question, write exactly: I don't know."
)


def build_prompt(question: str, passages: list[Passage]) -> str:
    """The instruction, the numbered passages, then the question."""
    parts = [INSTRUCTION]
    for number, passage in enumerate(passages, start=1):
        meta = passage.meta
        where = f"{passage.source}, {meta.title}, {meta.date or 'no date'}"
        parts.append(f"[{number}] {where}\n{passage.heading}\n{passage.text}")
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


def generate(
    client: Anthropic, question: str, passages: list[Passage]
) -> str:
    """Send the prompt to the model and return its answer's text."""
    prompt = build_prompt(question, passages)
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = ""
    for block in response.content:
        if block.type == "text":  # the model may think first
            answer += block.text
    return answer


def cited_sources(answer: str, passages: list[Passage]) -> list[str]:
    """The files of the passages the answer cites, in passage order."""
    sources: list[str] = []
    for number, passage in enumerate(passages, start=1):
        if f"[{number}]" in answer and passage.source not in sources:
            sources.append(passage.source)
    return sources
