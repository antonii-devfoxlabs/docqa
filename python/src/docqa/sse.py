"""The client's side of server-sent events: reading a stream such as POST
/ask/stream sends, one event at a time, as it arrives."""

import json
from collections.abc import Callable, Iterable, Iterator
from time import perf_counter
from typing import Any, NamedTuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def read_events(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Each event of a stream, as its name and its data, the moment its
    blank line arrives. A line that starts with a colon is a comment,
    such as a keep-alive ping, and is skipped. An event with no name is
    called "message", and the lines of a data field that spans several
    are joined with line breaks, as the HTML standard says."""
    name = "message"
    data: list[str] = []
    for line in lines:
        line = line.rstrip("\r\n")
        if not line:
            if data:
                yield name, "\n".join(data)
            name = "message"
            data = []
        elif not line.startswith(":"):
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                name = value
            elif field == "data":
                data.append(value)


class StreamError(Exception):
    """The server refused the request, or the answer broke off."""


class Timings(NamedTuple):
    """Seconds from before the request was sent until the passages came,
    until the first piece of the answer came (None if none did) and until
    the end; and how many pieces there were."""

    passages: float | None
    first_token: float | None
    whole: float
    pieces: int


def stream_answer(
    url: str, body: dict[str, Any], token: str, show: Callable[[str], None]
) -> tuple[dict[str, Any], Timings]:
    """POST body to url as the user the token belongs to, and read the
    events back: show gets each piece of the answer as it arrives. Returns
    the done event's data and when each part of the stream arrived."""
    request = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {token}",
        },
    )
    start = perf_counter()
    passages: float | None = None
    first: float | None = None
    pieces = 0
    try:
        response = urlopen(request)
    except HTTPError as error:
        detail = json.loads(error.read()).get("detail", error.reason)
        raise StreamError(f"{error.code}: {detail}") from None
    with response:
        lines = (line.decode("utf-8") for line in response)
        for name, data in read_events(lines):
            if name == "passages":
                passages = perf_counter() - start
            elif name == "token":
                if first is None:
                    first = perf_counter() - start
                pieces += 1
                show(json.loads(data)["text"])
            elif name == "error":
                raise StreamError(json.loads(data)["detail"])
            elif name == "done":
                finished: dict[str, Any] = json.loads(data)
                whole = perf_counter() - start
                return finished, Timings(passages, first, whole, pieces)
    raise StreamError("the stream ended with no done event")
