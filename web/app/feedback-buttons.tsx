import { useState } from "react";
import type { FormEvent } from "react";
import type { FeedbackRequest, Problem, Rating } from "../lib/types.ts";

/** Two buttons under a finished answer: was it right or wrong? A click
 * sends the rating at once, so it counts even if the reader leaves. After
 * Wrong, a note on what was wrong can follow: DocQA keeps one rating per
 * answer, so the rating with the note takes the first one's place. */
export function FeedbackButtons({ answerId }: { answerId: string }) {
  const [rating, setRating] = useState<Rating | null>(null);
  const [note, setNote] = useState("");
  const [thanks, setThanks] = useState("");
  const [problem, setProblem] = useState("");

  async function send(chosen: Rating, withNote: string) {
    setRating(chosen);
    setThanks("");
    setProblem("");
    const rated: FeedbackRequest = {
      answer_id: answerId,
      rating: chosen,
      note: withNote,
    };
    const reply = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(rated),
    });
    if (!reply.ok) {
      const refusal: Problem = await reply.json();
      setProblem(`${reply.status}: ${refusal.detail}`);
      return;
    }
    setThanks(
      withNote === "" ? "Thank you." : "Thank you, the note is saved.",
    );
  }

  function sendNote(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    send("down", note);
  }

  return (
    <div className="feedback">
      <p>
        Was this answer right?{" "}
        <button
          type="button"
          aria-pressed={rating === "up"}
          onClick={() => send("up", "")}
        >
          <span aria-hidden="true">👍</span> Right
        </button>{" "}
        <button
          type="button"
          aria-pressed={rating === "down"}
          onClick={() => send("down", "")}
        >
          <span aria-hidden="true">👎</span> Wrong
        </button>
      </p>
      {rating === "down" && (
        <form onSubmit={sendNote}>
          <label>
            What was wrong? (optional)
            <input
              maxLength={500}
              value={note}
              onChange={(event) => setNote(event.target.value)}
            />
          </label>
          <button disabled={note === ""}>Send Note</button>
        </form>
      )}
      {thanks !== "" && <p role="status">{thanks}</p>}
      {problem !== "" && <p role="alert">{problem}</p>}
    </div>
  );
}
