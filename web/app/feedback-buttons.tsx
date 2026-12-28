import { useState } from "react";
import type { FormEvent } from "react";
import { failureText, problemText } from "../lib/problems.ts";
import type { FeedbackRequest, Rating } from "../lib/types.ts";

/** Two buttons under a finished answer: was it right or wrong? A click
 * sends the rating at once, so it counts even if the reader leaves. After
 * Wrong, a note on what was wrong can follow: DocQA keeps one rating per
 * answer, so the rating with the note takes the first one's place. When
 * sending fails, the old choice comes back with the reason, so a pressed
 * button never claims a rating DocQA does not hold. */
export function FeedbackButtons({ answerId }: { answerId: string }) {
  const [rating, setRating] = useState<Rating | null>(null);
  const [note, setNote] = useState("");
  const [thanks, setThanks] = useState("");
  const [problem, setProblem] = useState("");
  const [sending, setSending] = useState(false);

  async function send(chosen: Rating, withNote: string) {
    const before = rating;
    setRating(chosen);
    setThanks("");
    setProblem("");
    setSending(true);
    const rated: FeedbackRequest = {
      answer_id: answerId,
      rating: chosen,
      note: withNote,
    };
    try {
      const reply = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(rated),
      });
      if (!reply.ok) {
        setRating(before);
        setProblem(problemText(reply.status, await reply.text()));
        return;
      }
      setThanks(
        withNote === "" ? "Thank you." : "Thank you, the note is saved.",
      );
    } catch (error) {
      setRating(before);
      setProblem(failureText(error));
    } finally {
      setSending(false);
    }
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
          disabled={sending}
          onClick={() => send("up", "")}
        >
          <span aria-hidden="true">👍</span> Right
        </button>{" "}
        <button
          type="button"
          aria-pressed={rating === "down"}
          disabled={sending}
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
          <button disabled={sending || note === ""}>Send Note</button>
        </form>
      )}
      {thanks !== "" && <p role="status">{thanks}</p>}
      {problem !== "" && <p role="alert">{problem}</p>}
    </div>
  );
}
