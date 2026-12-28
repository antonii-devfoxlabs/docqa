import {
  ANSWER_LIMIT,
  INSTRUCTIONS,
  QUESTION_LIMIT,
  parseSuggestions,
  suggestionPrompt,
} from "../../../lib/suggest.ts";
import {
  chosenProvider,
  missingKey,
  suggester,
} from "../../../lib/suggesters.ts";
import type { Provider } from "../../../lib/suggesters.ts";

/** A reply in DocQA's shape, {"detail": "a sentence"}, so the page reads
 * this route's refusals with the same problemText. */
function refusal(status: number, detail: string): Response {
  return Response.json({ detail }, { status });
}

/** POST /api/suggest: up to three questions the reader could ask next,
 * from the question asked and the answer DocQA gave. This route calls a
 * model itself, without DocQA: it reads no document and its output is
 * never part of an answer. Its body is checked here, because DocQA's
 * checks do not cover it. A hosted provider gets WAIT_SECONDS and one
 * try (lib/suggesters.ts); the local model's first call may take
 * minutes, while it downloads and loads. */
export async function POST(request: Request): Promise<Response> {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return refusal(422, "The body is not JSON");
  }
  if (
    typeof body !== "object" ||
    body === null ||
    !("question" in body) ||
    !("answer" in body) ||
    typeof body.question !== "string" ||
    typeof body.answer !== "string"
  ) {
    return refusal(422, "Send a question and an answer, both as text");
  }
  const { question, answer } = body;
  if (
    question.trim() === "" ||
    question.length > QUESTION_LIMIT ||
    answer.length > ANSWER_LIMIT
  ) {
    return refusal(
      422,
      `The question must have 1 to ${QUESTION_LIMIT} characters and the ` +
        `answer at most ${ANSWER_LIMIT}`,
    );
  }
  let provider: Provider;
  try {
    provider = chosenProvider();
  } catch (error) {
    // A wrong SUGGEST_PROVIDER is the server's setting, not the
    // browser's fault: say which value is wrong instead of a bare 500.
    const reason = error instanceof Error ? error.message : String(error);
    return refusal(503, reason);
  }
  const key = missingKey(provider);
  if (key !== undefined) {
    return refusal(503, `${key} is not set on the page's server`);
  }
  let reply: string;
  try {
    reply = await suggester(provider)(
      INSTRUCTIONS,
      suggestionPrompt(question, answer),
    );
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    return refusal(502, `The model for suggestions failed: ${reason}`);
  }
  return Response.json({ suggestions: parseSuggestions(reply, question) });
}
