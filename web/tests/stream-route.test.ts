import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { Server, ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { after, before, test } from "node:test";
import { POST } from "../app/api/ask/stream/route.ts";

// A stand-in for DocQA's POST /ask/stream on a free port. A test sets
// how it answers; streamed answers are written by the test itself, so it
// decides when each event goes out.
let answer: (response: ServerResponse) => void = () => {};
let seenAuthorization: string | undefined;
let leftEarly: Promise<void> = Promise.resolve();
let fakeDocqa: Server;

before(async () => {
  fakeDocqa = createServer((request, response) => {
    seenAuthorization = request.headers.authorization;
    leftEarly = new Promise((left) => response.on("close", () => left()));
    request.resume();
    request.on("end", () => answer(response));
  });
  await new Promise<void>((done) => fakeDocqa.listen(0, "127.0.0.1", done));
  const { port } = fakeDocqa.address() as AddressInfo;
  process.env.DOCQA_URL = `http://127.0.0.1:${port}`;
  process.env.DOCQA_TOKEN = "dq_server_token";
});

after(() => {
  fakeDocqa.closeAllConnections();
  fakeDocqa.close();
});

function askFromBrowser(signal?: AbortSignal): Request {
  return new Request("http://localhost:3000/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: '{"question": "Is the lamp shade safe?"}',
    signal,
  });
}

function startStream(response: ServerResponse): void {
  response.writeHead(200, { "Content-Type": "text/event-stream" });
  response.write('event: token\ndata: {"text":"The"}\n\n');
}

// A timeout, so a route that waits for the whole reply fails rather
// than hangs.
test(
  "each event reaches the browser before DocQA sends the next",
  { timeout: 5000 },
  async () => {
    // A route that read DocQA's whole reply first would hold the first
    // piece until the answer ended, and Ana would wait for all of it.
    let finish: () => void = () => {};
    answer = (response) => {
      startStream(response);
      finish = () => response.end("event: done\ndata: {}\n\n");
    };
    const response = await POST(askFromBrowser());
    assert.equal(seenAuthorization, "Bearer dq_server_token");
    assert.equal(response.status, 200);
    assert.equal(
      response.headers.get("Content-Type"),
      "text/event-stream; charset=utf-8",
    );
    const reader = response.body!.getReader();
    const first = await reader.read();
    assert.equal(
      new TextDecoder().decode(first.value),
      'event: token\ndata: {"text":"The"}\n\n',
    );
    finish();
    let rest = "";
    for (
      let next = await reader.read();
      !next.done;
      next = await reader.read()
    ) {
      rest += new TextDecoder().decode(next.value);
    }
    assert.equal(rest, "event: done\ndata: {}\n\n");
  },
);

test("a refusal before the stream comes back as JSON", async () => {
  const refusal = '{"detail":"GEMINI_API_KEY is not set on the server"}';
  answer = (response) => {
    response.writeHead(503, { "Content-Type": "application/json" });
    response.end(refusal);
  };
  const response = await POST(askFromBrowser());
  assert.equal(response.status, 503);
  assert.equal(response.headers.get("Content-Type"), "application/json");
  assert.equal(await response.text(), refusal);
});

test(
  "when the browser leaves, the request to DocQA stops",
  { timeout: 5000 },
  async () => {
    // Without it DocQA would keep the model writing for nobody, and the
    // next reader's question would wait for the local model.
    answer = startStream;
    const browser = new AbortController();
    const response = await POST(askFromBrowser(browser.signal));
    await response.body!.getReader().read();
    browser.abort();
    await leftEarly;
  },
);

test("502 with a sentence when DocQA does not answer", async () => {
  const running = process.env.DOCQA_URL;
  // Port 9 is the discard port: nothing listens on it here.
  process.env.DOCQA_URL = "http://127.0.0.1:9";
  try {
    const response = await POST(askFromBrowser());
    assert.equal(response.status, 502);
    assert.deepEqual(await response.json(), {
      detail: "DocQA does not answer: is uv run docqa serve running?",
    });
  } finally {
    process.env.DOCQA_URL = running;
  }
});
