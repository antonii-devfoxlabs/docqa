import type { Model } from "./types.ts";

/** The models the page offers, the four local ones first. TypeScript
 * checks each name against openapi.json; a model the contract adds
 * still has to be added here to be offered. A hosted model answers
 * only if its provider's key is set on DocQA's server: without it,
 * DocQA refuses with 503, and the page says so. */
export const MODELS: Model[] = [
  "Qwen/Qwen3-1.7B",
  "Qwen/Qwen3-4B-Instruct-2507",
  "microsoft/Phi-4-mini-instruct",
  "ibm-granite/granite-4.2-3b",
  "claude-haiku-5-5",
  "gemini-3.5-flash-lite",
  "gpt-6-luna",
];
