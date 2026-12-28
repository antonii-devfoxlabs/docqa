// Reading server-sent events, such as POST /ask/stream sends, in the
// browser or on the server: the same steps as python/src/docqa/sse.py.

/** One event of a stream: its name, and its data as text. */
export interface StreamEvent {
  name: string;
  data: string;
}

/** Reads the lines of one event, the text between two blank lines. A
 * line that starts with a colon is a comment, such as DocQA's keep-alive
 * ": ping", and is skipped. An event with no name is called "message",
 * and the lines of a data field that spans several are joined with line
 * breaks, as the HTML standard says. Gives null when there is no data,
 * as for a lone comment. */
export function parseEvent(lines: string): StreamEvent | null {
  let name = "message";
  const data: string[] = [];
  for (const line of lines.split("\n")) {
    if (line.startsWith(":")) {
      continue;
    }
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      name = value;
    } else if (field === "data") {
      data.push(value);
    }
  }
  return data.length === 0 ? null : { name, data: data.join("\n") };
}

/** Cuts every whole event off the front of the text that has arrived.
 * An event is whole once a blank line ends it. Gives the events and the
 * rest: the start of an event whose end has not arrived yet. */
export function cutEvents(text: string): {
  events: StreamEvent[];
  rest: string;
} {
  const events: StreamEvent[] = [];
  // The standard allows lines to end with \r\n as well as \n.
  let rest = text.replaceAll("\r\n", "\n");
  let end = rest.indexOf("\n\n");
  while (end !== -1) {
    const event = parseEvent(rest.slice(0, end));
    if (event !== null) {
      events.push(event);
    }
    rest = rest.slice(end + 2);
    end = rest.indexOf("\n\n");
  }
  return { events, rest };
}

/** Reads a stream of server-sent events as it arrives, and hands each
 * event to handle the moment its blank line comes. Resolves when the
 * stream ends. A chunk of the stream is not an event: one chunk can hold
 * half an event, or several, so the rest waits for the next chunk. */
export async function readEvents(
  body: ReadableStream<Uint8Array>,
  handle: (event: StreamEvent) => void,
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let waiting = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      return;
    }
    // stream: true keeps the first bytes of a letter whose last bytes
    // are in the next chunk, and puts them in front of that chunk.
    const cut = cutEvents(waiting + decoder.decode(value, { stream: true }));
    for (const event of cut.events) {
      handle(event);
    }
    waiting = cut.rest;
  }
}
