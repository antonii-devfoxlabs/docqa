import assert from "node:assert/strict";
import { test } from "node:test";
import { citedNumbers, previewOf, splitCitations } from "../lib/citations.ts";
import type { Hit } from "../lib/types.ts";

const passages: Hit[] = [
  {
    source: "lamp-shades.md",
    heading: "Cleaning",
    text: "Switch the lamp off and let the bulb cool first.",
    score: 0.93,
  },
  {
    source: "lamp-shades.md",
    heading: "Paper shades",
    text: "Paper shades are for indoor use only.",
    score: 0.41,
  },
];

test("[1] names the first passage, the best match", () => {
  const parts = splitCitations("Let the bulb cool first [1].", passages);
  assert.deepEqual(parts, [
    { kind: "text", text: "Let the bulb cool first " },
    { kind: "citation", number: 1, passage: passages[0] },
    { kind: "text", text: "." },
  ]);
});

test("a number DocQA never sent has no passage", () => {
  const parts = splitCitations("Indoors only [3].", passages);
  assert.deepEqual(parts[1], { kind: "citation", number: 3, passage: null });
});

test("[0] has no passage either", () => {
  const parts = splitCitations("Indoors only [0].", passages);
  assert.deepEqual(parts[1], { kind: "citation", number: 0, passage: null });
});

test("a citation still arriving stays text until its bracket closes", () => {
  assert.deepEqual(splitCitations("Indoors only [2", passages), [
    { kind: "text", text: "Indoors only [2" },
  ]);
  assert.equal(
    splitCitations("Indoors only [2]", passages)[1].kind,
    "citation",
  );
});

test("brackets around words are not a citation", () => {
  assert.deepEqual(splitCitations("[Dust it gently.] [1]", passages), [
    { kind: "text", text: "[Dust it gently.] " },
    { kind: "citation", number: 1, passage: passages[0] },
  ]);
});

test("two citations side by side keep no empty text between them", () => {
  const parts = splitCitations("Indoors [2][1]", passages);
  assert.deepEqual(
    parts.map((part) => part.kind),
    ["text", "citation", "citation"],
  );
});

test("citedNumbers gives each passage once, in the order of the answer", () => {
  const parts = splitCitations("A [2]. B [1]. C [2]. D [5].", passages);
  assert.deepEqual(citedNumbers(parts), [2, 1]);
});

test("a short text is its own preview", () => {
  assert.equal(
    previewOf("Paper shades are for indoor use only."),
    "Paper shades are for indoor use only.",
  );
});

test("a long text is cut after a whole word, with an ellipsis", () => {
  assert.equal(
    previewOf("Switch the lamp off and let the bulb cool first.", 20),
    "Switch the lamp off…",
  );
});
