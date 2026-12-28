// Where an answer is on its way, so the page can say what it waits for.

/** ready: nothing is on its way. searching: the question went out, and
 * DocQA is finding passages. reading: the passages came, and the model
 * reads them, but has not written a word yet; on the first question it
 * is loaded first. answering: the words are arriving. */
export type Stage = "ready" | "searching" | "reading" | "answering";

/** The stage after one event of DocQA's stream. An event that is not
 * one of the four, such as a new one a later DocQA sends, changes
 * nothing. */
export function nextStage(stage: Stage, event: string): Stage {
  if (event === "passages") {
    return "reading";
  }
  if (event === "token") {
    return "answering";
  }
  if (event === "done" || event === "error") {
    return "ready";
  }
  return stage;
}

// After this many seconds of waiting, the page says why it may take long.
export const LONG_WAIT_SECONDS = 15;

/** What the page says while the reader waits for the first words, or ""
 * once they arrive: from then on, the words show that work goes on. */
export function waitingText(
  stage: Stage,
  found: number,
  waited: number,
): string {
  let text: string;
  if (stage === "searching") {
    text = "Searching your documents…";
  } else if (stage === "reading") {
    text =
      found === 0
        ? "No passage found; the model is answering without one…"
        : `Found ${found} ${found === 1 ? "passage" : "passages"}; ` +
          "the model is reading them…";
  } else {
    return "";
  }
  if (waited >= LONG_WAIT_SECONDS) {
    text +=
      " The first question after DocQA starts loads its models first," +
      " which can take minutes.";
  }
  return text;
}
