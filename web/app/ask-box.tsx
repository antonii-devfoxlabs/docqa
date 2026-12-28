"use client";

import { useState } from "react";
import type { FormEvent } from "react";
import { readEvents } from "../lib/events.ts";
import type {
  AskRequest,
  Failed,
  Finished,
  Piece,
  Problem,
} from "../lib/types.ts";

export function AskBox() {
  const [question, setQuestion] = useState("");
  const [written, setWritten] = useState("");
  const [finished, setFinished] = useState<Finished | null>(null);
  const [problem, setProblem] = useState("");
  const [asking, setAsking] = useState(false);

  async function ask(event: FormEvent<HTMLFormElement>) {
    // A form sends its fields by loading a new page; this one stays.
    event.preventDefault();
    setAsking(true);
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
      if (streamed.name === "token") {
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

  return (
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
      {problem !== "" && <p role="alert">{problem}</p>}
      {written !== "" && (
        <section>
          <p>{finished === null ? written : finished.answer}</p>
          {finished !== null && (
            <p>Sources: {finished.sources.join(", ") || "none"}</p>
          )}
        </section>
      )}
    </form>
  );
}
