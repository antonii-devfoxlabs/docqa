import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, test } from "node:test";
import Anthropic from "@anthropic-ai/sdk";
import { GoogleGenAI } from "@google/genai";
import type { TextGenerationPipeline } from "@huggingface/transformers";
import OpenAI from "openai";
import {
  MAX_TOKENS,
  MODELS,
  askAnthropic,
  askGoogle,
  askLocal,
  askOpenAI,
  chosenProvider,
  missingKey,
  suggester,
} from "../lib/suggesters.ts";

interface Sent {
  url: string;
  body: Record<string, unknown>;
}

/** A fetch that never reaches the network: it keeps each request and
 * replies with the recorded body. The bodies below have the shape each
 * provider's API returns, as in DocQA's python/tests/test_providers.py. */
function fakeFetch(sent: Sent[], reply: unknown): typeof fetch {
  return async (input, init) => {
    // Anthropic's and OpenAI's SDKs pass a URL and the body in init;
    // Google's passes one Request that holds both.
    const request = input instanceof Request ? input : undefined;
    const url = request?.url ?? String(input);
    const body = request ? await request.text() : String(init?.body);
    sent.push({ url, body: JSON.parse(body) });
    return Response.json(reply);
  };
}

const saved = { ...process.env };
afterEach(() => {
  process.env = { ...saved };
});

test("Anthropic: system prompt, limit and text blocks", async () => {
  const sent: Sent[] = [];
  const client = new Anthropic({
    apiKey: "sk-ant-a-test-key",
    fetch: fakeFetch(sent, {
      id: "msg_1",
      type: "message",
      role: "assistant",
      model: MODELS.anthropic,
      content: [{ type: "text", text: "1. Why?\n2. How?" }],
      stop_reason: "end_turn",
      stop_sequence: null,
      usage: { input_tokens: 10, output_tokens: 6 },
    }),
    maxRetries: 0,
  });
  const reply = await askAnthropic(client, MODELS.anthropic)(
    "Rules.",
    "Ask.",
  );
  assert.equal(reply, "1. Why?\n2. How?");
  assert.match(sent[0].url, /\/v1\/messages$/);
  assert.equal(sent[0].body.model, MODELS.anthropic);
  assert.equal(sent[0].body.system, "Rules.");
  assert.equal(sent[0].body.max_tokens, MAX_TOKENS);
  assert.deepEqual(sent[0].body.messages, [
    { role: "user", content: "Ask." },
  ]);
});

test("Google: Interactions API, not stored, text without thoughts", async () => {
  const sent: Sent[] = [];
  const client = new GoogleGenAI({
    apiKey: "a-test-key",
    httpOptions: {
      fetch: fakeFetch(sent, {
        id: "interaction_1",
        status: "completed",
        steps: [
          { type: "thought", signature: "abc" },
          {
            type: "model_output",
            content: [{ type: "text", text: "1. Why?\n2. How?" }],
          },
        ],
      }),
    },
  });
  const reply = await askGoogle(client, MODELS.google)("Rules.", "Ask.");
  assert.equal(reply, "1. Why?\n2. How?");
  assert.match(sent[0].url, /\/interactions$/);
  assert.equal(sent[0].body.model, MODELS.google);
  assert.equal(sent[0].body.system_instruction, "Rules.");
  assert.equal(sent[0].body.input, "Ask.");
  assert.deepEqual(sent[0].body.generation_config, {
    max_output_tokens: MAX_TOKENS,
  });
  assert.equal(sent[0].body.store, false);
});

test("OpenAI: Responses API, not stored, output_text", async () => {
  const sent: Sent[] = [];
  const client = new OpenAI({
    apiKey: "sk-a-test-key",
    fetch: fakeFetch(sent, {
      id: "resp_1",
      object: "response",
      created_at: 0,
      status: "completed",
      model: MODELS.openai,
      output: [
        {
          type: "message",
          id: "msg_1",
          status: "completed",
          role: "assistant",
          content: [
            {
              type: "output_text",
              text: "1. Why?\n2. How?",
              annotations: [],
            },
          ],
        },
      ],
      parallel_tool_calls: true,
      tool_choice: "auto",
      tools: [],
    }),
    maxRetries: 0,
  });
  const reply = await askOpenAI(client, MODELS.openai)("Rules.", "Ask.");
  assert.equal(reply, "1. Why?\n2. How?");
  assert.match(sent[0].url, /\/responses$/);
  assert.equal(sent[0].body.model, MODELS.openai);
  assert.equal(sent[0].body.instructions, "Rules.");
  assert.equal(sent[0].body.input, "Ask.");
  assert.equal(sent[0].body.max_output_tokens, MAX_TOKENS);
  assert.equal(sent[0].body.store, false);
});

test("the local model is the default and needs no key", () => {
  delete process.env.SUGGEST_PROVIDER;
  assert.equal(chosenProvider(), "local");
  assert.equal(missingKey("local"), undefined);
});

test("an unknown provider is refused by name", () => {
  process.env.SUGGEST_PROVIDER = "mistral";
  assert.throws(chosenProvider, /SUGGEST_PROVIDER is mistral/);
});

test("a hosted provider needs its own key", () => {
  delete process.env.OPENAI_API_KEY;
  assert.equal(missingKey("openai"), "OPENAI_API_KEY");
  process.env.OPENAI_API_KEY = "  ";
  assert.equal(missingKey("openai"), "OPENAI_API_KEY");
  process.env.OPENAI_API_KEY = "sk-a-test-key";
  assert.equal(missingKey("openai"), undefined);
});

test("Google's SDK takes either of its two key variables", () => {
  delete process.env.GEMINI_API_KEY;
  delete process.env.GOOGLE_API_KEY;
  assert.equal(missingKey("google"), "GEMINI_API_KEY");
  process.env.GOOGLE_API_KEY = "a-test-key";
  assert.equal(missingKey("google"), undefined);
});

test("the local model: thinking off, loaded once, text of the reply", async () => {
  const calls: { messages: unknown; options: Record<string, unknown> }[] = [];
  let loads = 0;
  const generator = async (
    messages: { role: string; content: string }[],
    options: Record<string, unknown>,
  ) => {
    calls.push({ messages, options });
    return [
      {
        generated_text: [
          ...messages,
          { role: "assistant", content: "1. Why?\n2. How?" },
        ],
      },
    ];
  };
  const ask = askLocal(MODELS.local, async () => {
    loads += 1;
    return generator as unknown as TextGenerationPipeline;
  });
  assert.equal(await ask("Rules.", "Ask."), "1. Why?\n2. How?");
  await ask("Rules.", "Ask again.");
  assert.equal(loads, 1);
  assert.deepEqual(calls[0].messages, [
    { role: "system", content: "Rules." },
    { role: "user", content: "Ask." },
  ]);
  assert.equal(calls[0].options.max_new_tokens, MAX_TOKENS);
  assert.deepEqual(calls[0].options.tokenizer_encode_kwargs, {
    enable_thinking: false,
  });
});

/** A provider that is down: every request gets a 500, and each one is
 * counted. */
async function brokenProvider(): Promise<{
  url: string;
  count: () => number;
  stop: () => void;
}> {
  let requests = 0;
  const server = createServer((request, response) => {
    requests += 1;
    request.resume();
    response.writeHead(500, { "Content-Type": "application/json" });
    response.end(JSON.stringify({ error: { message: "down" } }));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    count: () => requests,
    stop: () => {
      server.closeAllConnections();
      server.close();
    },
  };
}

test("each hosted provider is asked once, never again on a failure", async () => {
  const down = await brokenProvider();
  try {
    process.env.ANTHROPIC_API_KEY = "sk-ant-a-test-key";
    process.env.ANTHROPIC_BASE_URL = down.url;
    await assert.rejects(suggester("anthropic")("Rules.", "Ask."));
    assert.equal(down.count(), 1);

    process.env.OPENAI_API_KEY = "sk-a-test-key";
    process.env.OPENAI_BASE_URL = `${down.url}/v1`;
    await assert.rejects(suggester("openai")("Rules.", "Ask."));
    assert.equal(down.count(), 2);

    const google = new GoogleGenAI({
      apiKey: "a-test-key",
      httpOptions: { baseUrl: down.url },
    });
    await assert.rejects(askGoogle(google, MODELS.google)("Rules.", "Ask."));
    assert.equal(down.count(), 3);
  } finally {
    down.stop();
  }
});
