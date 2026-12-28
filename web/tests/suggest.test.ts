import assert from "node:assert/strict";
import { test } from "node:test";
import { parseSuggestions, suggestionPrompt } from "../lib/suggest.ts";

test("keeps numbered and bulleted questions, without their markers", () => {
  const reply =
    "1. How do I reset my password?\n" +
    "- Can I change my email address?\n" +
    "3) What happens to my data when I leave?";
  assert.deepEqual(parseSuggestions(reply, "How do I sign in?"), [
    "How do I reset my password?",
    "Can I change my email address?",
    "What happens to my data when I leave?",
  ]);
});

test("drops lines that are not questions, and answers a model added", () => {
  const reply =
    "Here are three questions:\n" +
    "Question: How long does a refund take?\n" +
    "Answer: Five working days [3].\n" +
    "\n" +
    "Question 2: Can I cancel an order?";
  assert.deepEqual(parseSuggestions(reply, "How do refunds work?"), [
    "How long does a refund take?",
    "Can I cancel an order?",
  ]);
});

test("drops a line with no words, such as a lone question mark", () => {
  // Qwen3 0.6B put a lone "?" in its reply on 28 December 2026.
  const reply = "1. Where is the strainer?\n2. ?\n3. - ?";
  assert.deepEqual(parseSuggestions(reply, "Is it dishwasher safe?"), [
    "Where is the strainer?",
  ]);
});

test("drops the question already asked and repeats, ignoring case", () => {
  const reply =
    "How do refunds work?\n" +
    "How long does a refund take?\n" +
    "how long does a refund take ?";
  assert.deepEqual(parseSuggestions(reply, "How do refunds work?"), [
    "How long does a refund take?",
  ]);
});

test("keeps at most three, and none over 150 characters", () => {
  const long = `${"Why ".repeat(40)}?`;
  const reply = [long, "A?", "B?", "C?", "D?"].join("\n");
  assert.deepEqual(parseSuggestions(reply, "Q?"), ["A?", "B?", "C?"]);
});

test("an empty reply gives no suggestions", () => {
  assert.deepEqual(parseSuggestions("", "Q?"), []);
});

test("the prompt holds the question and the answer", () => {
  const prompt = suggestionPrompt("How do refunds work?", "In 5 days [1].");
  assert.match(prompt, /Question: How do refunds work\?/);
  assert.match(prompt, /Answer: In 5 days \[1\]\./);
});
