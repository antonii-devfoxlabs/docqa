import assert from "node:assert/strict";
import { test } from "node:test";
import { LONG_WAIT_SECONDS, nextStage, waitingText } from "../lib/stages.ts";
import type { Stage } from "../lib/stages.ts";

test("the stream's events move the stage on, in order", () => {
  let stage: Stage = "searching";
  const seen: Stage[] = [];
  for (const event of ["passages", "token", "token", "done"]) {
    stage = nextStage(stage, event);
    seen.push(stage);
  }
  assert.deepEqual(seen, ["reading", "answering", "answering", "ready"]);
});

test("an error event ends the wait; an unknown event changes nothing", () => {
  assert.equal(nextStage("reading", "error"), "ready");
  assert.equal(nextStage("reading", "progress"), "reading");
});

test("the page says what it waits for, until the first words", () => {
  assert.equal(waitingText("searching", 0, 2), "Searching your documents…");
  assert.equal(
    waitingText("reading", 3, 4),
    "Found 3 passages; the model is reading them…",
  );
  assert.equal(
    waitingText("reading", 1, 4),
    "Found 1 passage; the model is reading them…",
  );
  assert.equal(
    waitingText("reading", 0, 4),
    "No passage found; the model is answering without one…",
  );
  assert.equal(waitingText("answering", 3, 40), "");
  assert.equal(waitingText("ready", 0, 0), "");
});

test("a long wait says why", () => {
  assert.equal(
    waitingText("reading", 3, LONG_WAIT_SECONDS - 1),
    "Found 3 passages; the model is reading them…",
  );
  assert.equal(
    waitingText("reading", 3, LONG_WAIT_SECONDS),
    "Found 3 passages; the model is reading them… The first question " +
      "after DocQA starts loads its models first, which can take " +
      "minutes.",
  );
});
