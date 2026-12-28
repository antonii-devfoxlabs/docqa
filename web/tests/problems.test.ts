import assert from "node:assert/strict";
import { test } from "node:test";
import {
  failureText,
  problemText,
  wasCancelled,
} from "../lib/problems.ts";

test("DocQA's own refusal shows its sentence", () => {
  const body = '{"detail":"OPENAI_API_KEY is not set on the server"}';
  assert.equal(
    problemText(503, body),
    "503: OPENAI_API_KEY is not set on the server",
  );
});

test("FastAPI's 422 shows each wrong field, not [object Object]", () => {
  // The body DocQA sent for {"question": ""}, copied from a real run.
  const body =
    '{"detail":[{"type":"string_too_short","loc":["body","question"],' +
    '"msg":"String should have at least 1 character","input":"",' +
    '"ctx":{"min_length":1}}]}';
  assert.equal(
    problemText(422, body),
    "422: question: String should have at least 1 character",
  );
});

test("two wrong fields are both named", () => {
  const body = JSON.stringify({
    detail: [
      { loc: ["body", "question"], msg: "Extra inputs are not permitted" },
      { loc: ["body", "answer"], msg: "Extra inputs are not permitted" },
    ],
  });
  assert.equal(
    problemText(422, body),
    "422: question: Extra inputs are not permitted; " +
      "answer: Extra inputs are not permitted",
  );
});

test("a reply that is not JSON still gets a sentence", () => {
  const page = "<!DOCTYPE html><html><body>Internal Server Error</body>";
  assert.equal(
    problemText(500, page),
    "500: the server sent no explanation",
  );
  assert.equal(problemText(502, ""), "502: the server sent no explanation");
  assert.equal(
    problemText(500, '{"error":"no detail here"}'),
    "500: the server sent no explanation",
  );
});

test("no reply at all names the page's own server", () => {
  assert.equal(
    failureText(new TypeError("Failed to fetch")),
    "No reply from the page's server: is npm run dev still running?",
  );
  assert.equal(
    failureText(new SyntaxError("Unexpected token")),
    "Something went wrong in the page: Unexpected token",
  );
});

test("a cancel is told apart from a failure", () => {
  const stopping = new AbortController();
  stopping.abort();
  assert.equal(wasCancelled(stopping.signal.reason), true);
  assert.equal(wasCancelled(new TypeError("Failed to fetch")), false);
});
