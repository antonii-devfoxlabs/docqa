// Fails the build if a client component imports this file: the keys the
// SDKs read must never reach the browser.
import "server-only";
import Anthropic from "@anthropic-ai/sdk";
import { GoogleGenAI } from "@google/genai";
import type { TextGenerationPipeline } from "@huggingface/transformers";
import OpenAI from "openai";

/** Who runs the model that suggests questions: one of three hosted
 * providers, through its own TypeScript SDK, or an open-weight model in
 * this Node.js process, through Transformers.js. */
export type Provider = "anthropic" | "google" | "local" | "openai";

/** Instructions and a prompt in, the model's reply as text out. */
export type Suggester = (
  instructions: string,
  prompt: string,
) => Promise<string>;

// One small, low-priced model per hosted provider, the same as DocQA's
// Python uses (python/src/docqa/providers.py), and one small open-weight
// model, in the ONNX format Transformers.js runs, 4-bit. Providers rename
// and retire models: check their models pages before you rely on a name.
export const MODELS: Record<Provider, string> = {
  anthropic: "claude-haiku-5-5",
  google: "gemini-3.5-flash-lite",
  local: "onnx-community/Qwen3-0.6B-ONNX",
  openai: "gpt-6-luna",
};

// The environment variables each SDK reads its key from, the first one
// named in messages. The local model needs no key.
export const KEYS: Record<Provider, string[]> = {
  anthropic: ["ANTHROPIC_API_KEY"],
  google: ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
  local: [],
  openai: ["OPENAI_API_KEY"],
};

// Three short questions fit in far fewer; the limit keeps a model that
// runs on from costing more.
export const MAX_TOKENS = 200;

// How long a hosted provider may take. Each SDK retries a slow or failed
// request by default, two or four more times, so a suggestion could
// wait minutes; here it is asked once.
export const WAIT_SECONDS = 60;

/** Claude through Anthropic's SDK: the Messages API. */
export function askAnthropic(client: Anthropic, model: string): Suggester {
  return async (instructions, prompt) => {
    const message = await client.messages.create({
      model,
      max_tokens: MAX_TOKENS,
      system: instructions,
      messages: [{ role: "user", content: prompt }],
    });
    // The reply is a list of blocks; only text blocks hold its words.
    return message.content
      .map((block) => (block.type === "text" ? block.text : ""))
      .join("");
  };
}

/** Gemini through Google's SDK: the Interactions API. store: false asks
 * Google not to keep the interaction after it answers. */
export function askGoogle(client: GoogleGenAI, model: string): Suggester {
  return async (instructions, prompt) => {
    const interaction = await client.interactions.create(
      {
        model,
        system_instruction: instructions,
        input: prompt,
        generation_config: { max_output_tokens: MAX_TOKENS },
        store: false,
      },
      // This client's retries are set per request, not on the client.
      { retries: { strategy: "none" } },
    );
    return interaction.output_text ?? "";
  };
}

/** GPT through OpenAI's SDK: the Responses API. store: false asks OpenAI
 * not to keep the response after it answers. */
export function askOpenAI(client: OpenAI, model: string): Suggester {
  return async (instructions, prompt) => {
    const response = await client.responses.create({
      model,
      instructions,
      input: prompt,
      max_output_tokens: MAX_TOKENS,
      store: false,
    });
    return response.output_text;
  };
}

/** Loads an open-weight model for text generation, 4-bit. The library
 * is imported only here, the first time: its runtime is large, and a
 * server that calls a hosted provider never needs it. */
async function load(model: string): Promise<TextGenerationPipeline> {
  const { pipeline } = await import("@huggingface/transformers");
  return pipeline("text-generation", model, { dtype: "q4" });
}

/** An open-weight model in this process, through Transformers.js. The
 * first call downloads the model into Hugging Face's cache and loads it,
 * which takes seconds to minutes; later calls reuse it. A test passes
 * its own loadModel, so no model is downloaded. */
export function askLocal(
  model: string,
  loadModel: (model: string) => Promise<TextGenerationPipeline> = load,
): Suggester {
  let loading: Promise<TextGenerationPipeline> | undefined;
  return async (instructions, prompt) => {
    if (loading === undefined) {
      loading = loadModel(model);
    }
    const generator = await loading;
    const [output] = await generator(
      [
        { role: "system", content: instructions },
        { role: "user", content: prompt },
      ],
      {
        max_new_tokens: MAX_TOKENS,
        do_sample: false,
        // Qwen3's chat template asks it to think first, and the thinking
        // uses up the token limit before a single question is written.
        // Templates without this switch ignore it.
        tokenizer_encode_kwargs: { enable_thinking: false },
      },
    );
    // Given messages, the pipeline returns them with the model's reply
    // added as the last one. A message's content may also be a list of
    // parts, such as text and images; only the text is kept.
    const written = output.generated_text;
    const content =
      typeof written === "string" ? written : written.at(-1)?.content;
    if (typeof content === "string") {
      return content;
    }
    return (content ?? [])
      .map((part) => (part.type === "text" ? part.text : ""))
      .join("");
  };
}

/** The provider SUGGEST_PROVIDER names: local when it is not set. */
export function chosenProvider(): Provider {
  const name = process.env.SUGGEST_PROVIDER ?? "local";
  if (name in MODELS) {
    return name as Provider;
  }
  throw new Error(
    `SUGGEST_PROVIDER is ${name}: use anthropic, google, local or openai`,
  );
}

/** The key's variable when the provider needs a key that is not set, or
 * undefined when nothing is missing. */
export function missingKey(provider: Provider): string | undefined {
  const names = KEYS[provider];
  const set = names.some((name) => (process.env[name] ?? "").trim() !== "");
  return names.length === 0 || set ? undefined : names[0];
}

// The suggester last made, kept for the life of the server, so the local
// model is loaded once, not on every request.
let made: { provider: Provider; ask: Suggester } | undefined;

/** How the provider is asked. SUGGEST_MODEL, when set, names another
 * model of the same provider. Each SDK reads its key from the
 * environment. */
export function suggester(provider: Provider): Suggester {
  if (made !== undefined && made.provider === provider) {
    return made.ask;
  }
  const model = process.env.SUGGEST_MODEL || MODELS[provider];
  const timeout = WAIT_SECONDS * 1000;
  let ask: Suggester;
  if (provider === "anthropic") {
    ask = askAnthropic(new Anthropic({ timeout, maxRetries: 0 }), model);
  } else if (provider === "google") {
    ask = askGoogle(new GoogleGenAI({ httpOptions: { timeout } }), model);
  } else if (provider === "openai") {
    ask = askOpenAI(new OpenAI({ timeout, maxRetries: 0 }), model);
  } else {
    ask = askLocal(model);
  }
  made = { provider, ask };
  return ask;
}
