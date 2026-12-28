"use client";

import { useState } from "react";
import type { FormEvent } from "react";
import { citedNumbers, splitCitations } from "../lib/citations.ts";
import { readEvents } from "../lib/events.ts";
import type {
  AskRequest,
  Failed,
  Finished,
  Hit,
  Piece,
  Problem,
} from "../lib/types.ts";
import { CitedAnswer } from "./cited-answer.tsx";
import { FeedbackButtons } from "./feedback-buttons.tsx";
import { SourcePreviews } from "./source-previews.tsx";

export function AskBox() {
  const [question, setQuestion] = useState("");
  const [passages, setPassages] = useState<Hit[]>([]);
  const [written, setWritten] = useState("");
  const [finished, setFinished] = useState<Finished | null>(null);
  const [problem, setProblem] = useState("");
  const [asking, setAsking] = useState(false);

  async function ask(event: FormEvent<HTMLFormElement>) {
    // A form sends its fields by loading a new page; this one stays.
    event.preventDefault();
    setAsking(true);
    setPassages([]);
    setWritten("");
    setFinished(null);
    setProblem("");
    const asked: AskRequest = { question };
    const reply = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(asked),
    });
    if (!reply.ok || reply.body === null) {
      // A refusal comes before the stream starts, as JSON.
      const refusal: Problem = await reply.json();
      setProblem(`${reply.status}: ${refusal.detail}`);
      setAsking(false);
      return;
    }
    let ended = false;
    await readEvents(reply.body, (streamed) => {
      if (streamed.name === "passages") {
        // The first event: what DocQA found, best first, before the
        // model writes a word.
        const found: Hit[] = JSON.parse(streamed.data);
        setPassages(found);
      } else if (streamed.name === "token") {
        const piece: Piece = JSON.parse(streamed.data);
        // Several pieces can arrive before React draws again, so each
        // one is added to the text as it is then, not as it was when
        // ask began.
        setWritten((before) => before + piece.text);
      } else if (streamed.name === "done") {
        const done: Finished = JSON.parse(streamed.data);
        setFinished(done);
        ended = true;
      } else if (streamed.name === "error") {
        const failed: Failed = JSON.parse(streamed.data);
        setProblem(`The answer broke off: ${failed.detail}`);
        ended = true;
      }
    });
    if (!ended) {
      setProblem("The answer broke off: the stream ended early");
    }
    setAsking(false);
  }

  const parts = splitCitations(
    finished === null ? written : finished.answer,
    passages,
  );
  // DocQA decides what the whole answer cites: nothing when it declined,
  // even if numbers are in its text.
  const linked = finished === null || finished.sources.length > 0;

  // The answer stands after the question's form, not inside it: the
  // feedback has a form of its own, and HTML allows no form in a form.
  return (
    <>
      <form onSubmit={ask}>
        <label>
          Your question
          <input
            maxLength={500}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
          />
        </label>
        <button disabled={asking || question === ""}>
          {asking ? "Asking…" : "Ask"}
        </button>
      </form>
      {problem !== "" && <p role="alert">{problem}</p>}
      {written !== "" && <CitedAnswer parts={parts} linked={linked} />}
      {finished !== null && (
        // A new answer has a new id, and a new key gives it new buttons,
        // with nothing chosen yet.
        <FeedbackButtons key={finished.id} answerId={finished.id} />
      )}
      {passages.length > 0 && (
        <SourcePreviews
          passages={passages}
          cited={linked ? citedNumbers(parts) : []}
        />
      )}
    </>
  );
}
