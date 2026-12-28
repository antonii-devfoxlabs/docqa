import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { Server } from "node:http";
import type { AddressInfo } from "node:net";
import { after, before, test } from "node:test";
import { POST } from "../app/api/suggest/route.ts";

// A stand-in for OpenAI's API on a free port: the route's real SDK
// client talks to it through OPENAI_BASE_URL, with a test key. It
// answers with the status and text a test sets and keeps the body the
// SDK sent.
let reply = { status: 200, text: "" };
let sentBodies: Record<string, unknown>[] = [];
let fakeOpenAI: Server;

function openAIResponse(text: string): string {
  return JSON.stringify({
    id: "resp_1",
    object: "response",
    created_at: 0,
    status: "completed",
    model: "gpt-6-luna",
    output: [
      {
        type: "message",
        id: "msg_1",
        status: "completed",
        role: "assistant",
        content: [{ type: "output_text", text, annotations: [] }],
      },
    ],
    parallel_tool_calls: true,
    tool_choice: "auto",
    tools: [],
  });
}

before(async () => {
  fakeOpenAI = createServer((request, response) => {
    let body = "";
    request.on("data", (chunk) => (body += chunk));
    request.on("end", () => {
      sentBodies.push(JSON.parse(body));
      response.writeHead(reply.status, {
        "Content-Type": "application/json",
      });
      response.end(
        reply.status === 200
          ? openAIResponse(reply.text)
          : JSON.stringify({ error: { message: reply.text } }),
      );
    });
  });
  await new Promise<void>((done) => fakeOpenAI.listen(0, "127.0.0.1", done));
  const { port } = fakeOpenAI.address() as AddressInfo;
  process.env.SUGGEST_PROVIDER = "openai";
  process.env.OPENAI_BASE_URL = `http://127.0.0.1:${port}/v1`;
  process.env.OPENAI_API_KEY = "sk-a-test-key";
});

after(() => {
  fakeOpenAI.closeAllConnections();
  fakeOpenAI.close();
});

function suggestFromBrowser(body: unknown): Request {
  return new Request("http://localhost:3000/api/suggest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
}

test("asks the model and returns its questions, cleaned", async () => {
  reply = {
    status: 200,
    text: "1. How long does a refund take?\nAnswer: 5 days.\n2. Can I cancel?",
  };
  sentBodies = [];
  const response = await POST(
    suggestFromBrowser({
      question: "How do refunds work?",
      answer: "Refunds go back to the card [1].",
    }),
  );
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), {
    suggestions: ["How long does a refund take?", "Can I cancel?"],
  });
  assert.equal(sentBodies.length, 1);
  assert.equal(sentBodies[0].store, false);
  assert.match(String(sentBodies[0].input), /How do refunds work\?/);
  assert.match(String(sentBodies[0].input), /back to the card \[1\]/);
});

test("refuses a body that is not JSON", async () => {
  const response = await POST(suggestFromBrowser("not json"));
  assert.equal(response.status, 422);
  assert.deepEqual(await response.json(), { detail: "The body is not JSON" });
});

test("refuses a body without both texts, and asks no model", async () => {
  sentBodies = [];
  const response = await POST(suggestFromBrowser({ question: "Why?" }));
  assert.equal(response.status, 422);
  assert.equal(sentBodies.length, 0);
});

test("refuses an empty question and an answer over the limit", async () => {
  sentBodies = [];
  for (const body of [
    { question: "  ", answer: "Yes." },
    { question: "Why?", answer: "x".repeat(4001) },
    { question: "x".repeat(501), answer: "Yes." },
  ]) {
    const response = await POST(suggestFromBrowser(body));
    assert.equal(response.status, 422);
  }
  assert.equal(sentBodies.length, 0);
});

test("a missing key is a 503 that names the variable", async () => {
  const key = process.env.OPENAI_API_KEY;
  delete process.env.OPENAI_API_KEY;
  try {
    const response = await POST(
      suggestFromBrowser({ question: "Why?", answer: "Because." }),
    );
    assert.equal(response.status, 503);
    assert.deepEqual(await response.json(), {
      detail: "OPENAI_API_KEY is not set on the page's server",
    });
  } finally {
    process.env.OPENAI_API_KEY = key;
  }
});

test("a provider name that does not exist is a 503 that names it", async () => {
  sentBodies = [];
  const provider = process.env.SUGGEST_PROVIDER;
  process.env.SUGGEST_PROVIDER = "openia";
  try {
    const response = await POST(
      suggestFromBrowser({ question: "Why?", answer: "Because." }),
    );
    assert.equal(response.status, 503);
    assert.deepEqual(await response.json(), {
      detail:
        "SUGGEST_PROVIDER is openia: use anthropic, google, local or openai",
    });
  } finally {
    process.env.SUGGEST_PROVIDER = provider;
  }
  assert.equal(sentBodies.length, 0);
});

test("a provider's refusal becomes a 502 with the reason", async () => {
  reply = { status: 400, text: "The model does not exist" };
  const response = await POST(
    suggestFromBrowser({ question: "Why?", answer: "Because." }),
  );
  assert.equal(response.status, 502);
  const { detail } = (await response.json()) as { detail: string };
  assert.match(detail, /^The model for suggestions failed: /);
  assert.match(detail, /The model does not exist/);
});
