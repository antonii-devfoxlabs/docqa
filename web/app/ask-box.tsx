"use client";

import { useState } from "react";
import type { FormEvent } from "react";
import { citedNumbers, splitCitations } from "../lib/citations.ts";
import { readEvents } from "../lib/events.ts";
import { MODELS } from "../lib/models.ts";
import {
  failureText,
  problemText,
  wasCancelled,
} from "../lib/problems.ts";
import { nextStage, waitingText } from "../lib/stages.ts";
import type { Stage } from "../lib/stages.ts";
import type { Suggestions } from "../lib/suggest.ts";
import type {
  AskRequest,
  Failed,
  Finished,
  Hit,
  Model,
  Piece,
} from "../lib/types.ts";
import { CitedAnswer } from "./cited-answer.tsx";
import { FeedbackButtons } from "./feedback-buttons.tsx";
import { SourcePreviews } from "./source-previews.tsx";

/** The questions suggested for one answer, or why there are none. */
interface Suggested {
  answerId: string;
  questions: string[];
  problem: string;
}

export function AskBox() {
  const [question, setQuestion] = useState("");
  const [model, setModel] = useState<Model>(MODELS[0]);
  const [passages, setPassages] = useState<Hit[]>([]);
  const [written, setWritten] = useState("");
  const [finished, setFinished] = useState<Finished | null>(null);
  const [problem, setProblem] = useState("");
  const [stage, setStage] = useState<Stage>("ready");
  const [waited, setWaited] = useState(0);
  const [stopper, setStopper] = useState<AbortController | null>(null);
  const [cancelled, setCancelled] = useState(false);
  const [suggested, setSuggested] = useState<Suggested | null>(null);

  async function ask(event: FormEvent<HTMLFormElement>) {
    // A form sends its fields by loading a new page; this one stays.
    event.preventDefault();
    const stopping = new AbortController();
    setStopper(stopping);
    setStage("searching");
    setWaited(0);
    setPassages([]);
    setWritten("");
    setFinished(null);
    setProblem("");
    setCancelled(false);
    // One tick a second for as long as the answer is on its way.
    const clock = setInterval(() => {
      setWaited((before) => before + 1);
    }, 1000);
    try {
      await stream({ question, model }, stopping.signal);
    } catch (error) {
      // No reply at all, or the reader pressed Stop: either way the
      // stream is over, and the page says which.
      if (wasCancelled(error)) {
        setCancelled(true);
      } else {
        setProblem(failureText(error));
      }
    } finally {
      // Runs after every ending, a thrown error included, so the box
      // never stays busy.
      clearInterval(clock);
      setStopper(null);
      setStage("ready");
    }
  }

  /** Sends the question, and shows the answer as it arrives. Throws when
   * nothing answers, and when the reader stops it. */
  async function stream(asked: AskRequest, signal: AbortSignal) {
    const reply = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(asked),
      signal,
    });
    if (!reply.ok || reply.body === null) {
      // A refusal comes before the stream starts. Its body is read as
      // text: it may be DocQA's JSON, FastAPI's list, or not JSON at all.
      setProblem(problemText(reply.status, await reply.text()));
      return;
    }
    let ended = false;
    try {
      await readEvents(reply.body, (streamed) => {
        setStage((before) => nextStage(before, streamed.name));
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
          if (!done.declined) {
            // Not awaited: the answer is whole, and the box is ready for
            // the next question while the suggestions are on their way.
            suggestNext(asked.question, done);
          }
        } else if (streamed.name === "error") {
          const failed: Failed = JSON.parse(streamed.data);
          setProblem(`The answer broke off: ${failed.detail}`);
          ended = true;
        }
      });
    } catch (error) {
      // The reply had started, so the page's server did answer: the
      // connection broke on the way. A Stop is not this; it goes on to
      // ask's catch.
      if (error instanceof TypeError) {
        setProblem("The answer broke off: the connection was lost");
        return;
      }
      throw error;
    }
    if (!ended) {
      setProblem("The answer broke off: the stream ended early");
    }
  }

  /** Asks the page's server for questions to ask next, and keeps them
   * with the id of the answer they belong to. They are an extra: when
   * they fail, one quiet line says why, and nothing else changes. */
  async function suggestNext(asked: string, done: Finished) {
    let problem = "";
    let questions: string[] = [];
    try {
      const reply = await fetch("/api/suggest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: asked, answer: done.answer }),
      });
      if (reply.ok) {
        const suggestions: Suggestions = await reply.json();
        questions = suggestions.suggestions;
      } else {
        problem = problemText(reply.status, await reply.text());
      }
    } catch (error) {
      problem = failureText(error);
    }
    setSuggested({ answerId: done.id, questions, problem });
  }

  const parts = splitCitations(
    finished === null ? written : finished.answer,
    passages,
  );
  // DocQA decides what the whole answer cites: nothing when it declined,
  // even if numbers are in its text.
  const linked = finished === null || finished.sources.length > 0;
  const waiting = waitingText(stage, passages.length, waited);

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
        <label>
          Model
          <select
            value={model}
            onChange={(event) =>
              setModel(MODELS[event.target.selectedIndex])
            }
          >
            {MODELS.map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
        <button disabled={stage !== "ready" || question === ""}>Ask</button>
        {stopper !== null && (
          <button type="button" onClick={() => stopper.abort()}>
            Stop
          </button>
        )}
      </form>
      {waiting !== "" && (
        <p role="status" className="waiting">
          {waiting}
          {/* Hidden from screen readers: they would read it every second. */}
          <span aria-hidden="true"> {waited} s</span>
        </p>
      )}
      {problem !== "" && <p role="alert">{problem}</p>}
      {written !== "" && <CitedAnswer parts={parts} linked={linked} />}
      {cancelled && (
        <p role="status" className="cancelled">
          Cancelled. What came so far is not a whole answer, so it cannot be
          rated.
        </p>
      )}
      {finished !== null && finished.declined && (
        <p className="declined">
          The documents you may read do not answer this. Try other words, or
          ask about one of the documents listed below.
        </p>
      )}
      {finished !== null && !finished.declined && !linked && (
        <p className="declined">
          This answer cites no passage. Check it against the passages below
          before you rely on it.
        </p>
      )}
      {finished !== null && (
        // A new answer has a new id, and a new key gives it new buttons,
        // with nothing chosen yet.
        <FeedbackButtons key={finished.id} answerId={finished.id} />
      )}
      {finished !== null && suggested?.answerId === finished.id && (
        // Only the suggestions for the answer on the page: those for an
        // earlier answer that arrive late are not shown.
        <div className="suggestions">
          {suggested.questions.length > 0 && <p>Try asking:</p>}
          {suggested.questions.map((next) => (
            <button
              key={next}
              type="button"
              onClick={() => setQuestion(next)}
            >
              {next}
            </button>
          ))}
          {suggested.problem !== "" && (
            <p className="quiet">No suggestions: {suggested.problem}</p>
          )}
        </div>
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
