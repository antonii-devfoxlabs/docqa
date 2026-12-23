"""Turn a follow-up question into one that stands alone, from the
conversation before it, so that search can answer it. "And a teapot?"
after "How long do I have to return a mug?" becomes "How long do I have
to return a teapot?"."""

import json
from pathlib import Path

from docqa.context import Generator, reply_to
from docqa.rewrite import REWRITER, load_rewriter
from docqa.search import words
from docqa.vectors import text_key

# Saved with the questions. Raise it when the instruction or the number of
# turns changes: questions written by older code are then written again.
VERSION = 2

# The last turns the model reads: a turn is one question and its answer.
# People point back at the last turn or two, rarely further.
TURNS = 3

# Sent after the conversation and the next question, as the customer's
# own last message: Qwen3 1.7B rewrote 16 of DocQA's 18 follow-ups this
# way, and none when the conversation came as lines of one message with
# leave to copy a question that already stands alone.
INSTRUCTION = (
    "Write my last question again as one complete question that names"
    " everything it is about, so that someone who has not read this"
    " conversation understands it. Answer with the question only."
)

# The share of the customer's own words a rewrite must keep. Every good
# rewrite of DocQA's follow-ups kept half or more; the one that replaced a
# new question with the topic before it kept none.
KEEP = 0.5

# One question, with room to spare.
TOKENS = 60

# A message of a conversation, as chat.json holds it: a role, "user" or
# "assistant", and the text.
Message = dict[str, str]


def last_turns(history: list[Message], turns: int = TURNS) -> list[Message]:
    """The messages of the last turns, oldest first. A turn is a user's
    question and the answer after it, so that is two messages a turn."""
    return history[-2 * turns :] if turns else []


def build_messages(history: list[Message], question: str) -> list[Message]:
    """The last turns as they were said, the next question, then the
    instruction: the model reads a conversation it knows how to read."""
    return [
        *last_turns(history),
        {"role": "user", "content": question},
        {"role": "user", "content": INSTRUCTION},
    ]


def keeps_words(question: str, written: str) -> bool:
    """Whether a rewrite keeps at least KEEP of the question's own words.
    A rewrite may add words from the conversation; one that drops what
    the customer typed is about something else."""
    typed = words(question)
    if not typed:
        return True
    return len(typed & words(written)) / len(typed) >= KEEP


def standalone(
    generator: Generator, history: list[Message], question: str
) -> str:
    """The question as the model rewrote it: the first line of its answer.
    With no history there is nothing to rewrite, and no model is asked. A
    rewrite that lost the question's own words gives way to the question
    as it was typed."""
    if not history:
        return question
    written = reply_to(generator, build_messages(history, question), TOKENS)
    written = written.split("\n")[0].strip()
    if not written or not keeps_words(question, written):
        return question
    return written


def joined(history: list[Message], question: str) -> str:
    """The customer's earlier questions and the new one, one line each:
    what a search gets when it is sent the conversation as it is."""
    asked = [
        message["content"]
        for message in last_turns(history)
        if message["role"] == "user"
    ]
    return "\n".join([*asked, question])


def standalone_path(folder: Path, generator_name: str) -> Path:
    """One file of rewritten questions per model, beside the store."""
    name = generator_name.replace("/", "--")
    return folder / ".docqa" / "followups" / f"{name}.json"


def standalone_questions(
    folder: Path,
    conversations: list[tuple[list[Message], str]],
    generator_name: str = REWRITER,
) -> tuple[list[str], int]:
    """The standalone question for each (history, question), in order, and
    how many the model had to write. Questions saved by an earlier run are
    used again; a question with no history is its own standalone one."""
    path = standalone_path(folder, generator_name)
    made_by: dict[str, str | int] = {
        "version": VERSION,
        "generator": generator_name,
    }
    saved: dict[str, str] = {}
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["made_by"] == made_by:
            saved = stored["questions"]
    generator = None
    count = 0
    found = []
    for history, question in conversations:
        if not history:
            found.append(question)
            continue
        key = text_key(json.dumps(build_messages(history, question)))
        if key not in saved:
            if generator is None:
                generator = load_rewriter(generator_name)
            saved[key] = standalone(generator, history, question)
            count += 1
        found.append(saved[key])
    if count:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"made_by": made_by, "questions": saved}, indent=1)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    return found, count


def read_history(path: Path) -> list[Message]:
    """The conversation in a chat file, or none when there is no file yet.
    Raises ValueError when the file is not a list of messages with a
    role and a text each."""
    if not path.exists():
        return []
    history = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(history, list) or not all(
        isinstance(message, dict)
        and message.get("role") in ("user", "assistant")
        and isinstance(message.get("content"), str)
        for message in history
    ):
        raise ValueError(f"{path} is not a list of messages")
    return history


def save_turn(
    path: Path, history: list[Message], question: str, answer: str
) -> None:
    """Add one turn, the customer's own words and the answer, to the chat
    file. The file is written whole, through a partial file, so a run
    stopped halfway never leaves half a conversation."""
    turn = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    text = json.dumps([*history, *turn], indent=2, ensure_ascii=False)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text + "\n", encoding="utf-8")
    partial.replace(path)
