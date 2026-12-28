"use client";

import { useState } from "react";
import type { FormEvent } from "react";
import type { Answer, AskRequest, Problem } from "../lib/types.ts";

export function AskBox() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [problem, setProblem] = useState("");
  const [asking, setAsking] = useState(false);

  async function ask(event: FormEvent<HTMLFormElement>) {
    // A form sends its fields by loading a new page; this one stays.
    event.preventDefault();
    setAsking(true);
    setAnswer(null);
    setProblem("");
    const asked: AskRequest = { question };
    const reply = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(asked),
    });
    // /api/ask passes DocQA's reply on as it came, so the contract's
    // types for POST /ask describe it.
    if (reply.ok) {
      const answer: Answer = await reply.json();
      setAnswer(answer);
    } else {
      const refusal: Problem = await reply.json();
      setProblem(`${reply.status}: ${refusal.detail}`);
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
      {answer !== null && (
        <section>
          <p>{answer.answer}</p>
          <p>Sources: {answer.sources.join(", ") || "none"}</p>
        </section>
      )}
    </form>
  );
}
