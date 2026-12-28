import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { IncomingHttpHeaders, Server } from "node:http";
import type { AddressInfo } from "node:net";
import { after, before, test } from "node:test";
import { POST } from "../app/api/ask/route.ts";

interface Seen {
  authorization: string | undefined;
  body: string;
}

// A stand-in for DocQA on a free port: it answers with the status and
// body a test sets, after the delay it sets, and keeps what the route
// sent it.
let reply = { status: 200, body: "{}", delayMs: 0 };
let seen: Seen = { authorization: undefined, body: "" };
let fakeDocqa: Server;

function keep(headers: IncomingHttpHeaders, body: string): void {
  seen = { authorization: headers.authorization, body };
}

before(async () => {
  fakeDocqa = createServer((request, response) => {
    let body = "";
    request.on("data", (chunk) => (body += chunk));
    request.on("end", () => {
      keep(request.headers, body);
      setTimeout(() => {
        response.writeHead(reply.status, {
          "Content-Type": "application/json",
        });
        response.end(reply.body);
      }, reply.delayMs);
    });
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

function askFromBrowser(
  body: string,
  headers: Record<string, string> = {},
): Request {
  return new Request("http://localhost:3000/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body,
  });
}

test("sends the question on, signed in with the server's token", async () => {
  reply = {
    status: 200,
    body: '{"answer": "Yes.", "sources": []}',
    delayMs: 0,
  };
  const question = '{"question": "Is the lamp shade safe?"}';
  const response = await POST(askFromBrowser(question));
  assert.equal(seen.authorization, "Bearer dq_server_token");
  assert.equal(seen.body, question);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { answer: "Yes.", sources: [] });
});

test("a token the browser sends is never passed on", async () => {
  reply = { status: 200, body: "{}", delayMs: 0 };
  await POST(
    askFromBrowser('{"question": "x"}', {
      Authorization: "Bearer dq_someone_else",
    }),
  );
  assert.equal(seen.authorization, "Bearer dq_server_token");
});

test("DocQA's refusal comes back as it is", async () => {
  const refusal = '{"detail":"ANTHROPIC_API_KEY is not set on the server"}';
  reply = { status: 503, body: refusal, delayMs: 0 };
  const response = await POST(askFromBrowser('{"question": "x"}'));
  assert.equal(response.status, 503);
  assert.equal(await response.text(), refusal);
});

test("502 with a sentence when DocQA does not answer", async () => {
  const running = process.env.DOCQA_URL;
  // Port 9 is the discard port: nothing listens on it here.
  process.env.DOCQA_URL = "http://127.0.0.1:9";
  try {
    const response = await POST(askFromBrowser('{"question": "x"}'));
    assert.equal(response.status, 502);
    assert.deepEqual(await response.json(), {
      detail: "DocQA does not answer: is uv run docqa serve running?",
    });
  } finally {
    process.env.DOCQA_URL = running;
  }
});

test("504, not 502, when DocQA is slower than the wait", async () => {
  // A slow first answer once came back as "DocQA does not answer": Node's
  // fetch gave up after its own five minutes, and the route took that for
  // a server that is not running.
  reply = { status: 200, body: "{}", delayMs: 2000 };
  process.env.DOCQA_WAIT_SECONDS = "0.2";
  try {
    const response = await POST(askFromBrowser('{"question": "x"}'));
    assert.equal(response.status, 504);
    assert.deepEqual(await response.json(), {
      detail: "DocQA was too slow; the first question loads its models",
    });
  } finally {
    delete process.env.DOCQA_WAIT_SECONDS;
  }
});

test("504 too when Node's own fetch stops waiting first", async () => {
  // Node's fetch gives up on a reply after 300 seconds, whatever
  // DOCQA_WAIT_SECONDS says, and it fails with a TypeError whose cause
  // is UND_ERR_HEADERS_TIMEOUT, not with a TimeoutError. That is still
  // a slow DocQA, never one that is not running.
  const realFetch = globalThis.fetch;
  globalThis.fetch = () =>
    Promise.reject(
      new TypeError("fetch failed", {
        cause: { code: "UND_ERR_HEADERS_TIMEOUT" },
      }),
    );
  try {
    const response = await POST(askFromBrowser('{"question": "x"}'));
    assert.equal(response.status, 504);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("a missing token is not reported as DocQA not running", async () => {
  // Any error used to become "is uv run docqa serve running?", which
  // sent the reader to the wrong terminal.
  const token = process.env.DOCQA_TOKEN;
  delete process.env.DOCQA_TOKEN;
  try {
    await assert.rejects(
      POST(askFromBrowser('{"question": "x"}')),
      /DOCQA_TOKEN is not set/,
    );
  } finally {
    process.env.DOCQA_TOKEN = token;
  }
});
