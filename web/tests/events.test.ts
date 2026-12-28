import assert from "node:assert/strict";
import { test } from "node:test";
import { cutEvents, parseEvent, readEvents } from "../lib/events.ts";
import type { StreamEvent } from "../lib/events.ts";

/** A stream that delivers these chunks, one by one, as a network would. */
function arriving(chunks: (string | Uint8Array)[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(
          typeof chunk === "string" ? encoder.encode(chunk) : chunk,
        );
      }
      controller.close();
    },
  });
}

async function eventsOf(
  chunks: (string | Uint8Array)[],
): Promise<StreamEvent[]> {
  const seen: StreamEvent[] = [];
  await readEvents(arriving(chunks), (event) => seen.push(event));
  return seen;
}

test("an event cut between two chunks comes out whole", async () => {
  const events = await eventsOf([
    'event: token\ndata: {"text":"The',
    '"}\n\nevent: token\ndata: {"text":" lamp"}\n\n',
  ]);
  assert.deepEqual(events, [
    { name: "token", data: '{"text":"The"}' },
    { name: "token", data: '{"text":" lamp"}' },
  ]);
});

test("nothing is handed on before the blank line", async () => {
  const events = await eventsOf(['event: done\ndata: {"answer":"Yes."}\n']);
  assert.deepEqual(events, []);
});

test("a ping comment is skipped", async () => {
  const events = await eventsOf([": ping\n\nevent: done\ndata: {}\n\n"]);
  assert.deepEqual(events, [{ name: "done", data: "{}" }]);
});

test("a letter whose bytes arrive in two chunks stays whole", async () => {
  // "é" is two bytes in UTF-8; the chunk boundary falls between them.
  const bytes = new TextEncoder().encode('data: {"text":"café"}\n\n');
  const cut = bytes.indexOf(0xc3) + 1;
  const events = await eventsOf([bytes.slice(0, cut), bytes.slice(cut)]);
  assert.deepEqual(events, [{ name: "message", data: '{"text":"café"}' }]);
});

test("lines that end with \\r\\n read the same", async () => {
  const events = await eventsOf(["event: token\r\ndata: a\r", "\n\r\n"]);
  assert.deepEqual(events, [{ name: "token", data: "a" }]);
});

test("a data field over two lines is joined with a line break", () => {
  assert.deepEqual(parseEvent("data: one\ndata: two"), {
    name: "message",
    data: "one\ntwo",
  });
});

test("cutEvents keeps the start of an unfinished event", () => {
  assert.deepEqual(cutEvents("event: done\ndata: {}\n\nevent: tok"), {
    events: [{ name: "done", data: "{}" }],
    rest: "event: tok",
  });
});
