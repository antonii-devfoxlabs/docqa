// Questions the reader could ask next, suggested under a whole answer.
// The page's own server asks a model for them directly, not through
// DocQA: they read no document, cite nothing and are never rated, and a
// click only puts one in the question box, where DocQA answers it as any
// other question.

/** The reply of the page's POST /api/suggest. */
export interface Suggestions {
  suggestions: string[];
}

// At most this many suggestions, each at most this many characters.
export const SUGGESTION_COUNT = 3;
export const SUGGESTION_LIMIT = 150;
// The most the route accepts: DocQA's own limit for a question, and
// room for a long answer.
export const QUESTION_LIMIT = 500;
export const ANSWER_LIMIT = 4000;

/** What every model is told, whichever provider runs it. */
export const INSTRUCTIONS =
  "You suggest follow-up questions for a help centre. Reply with three " +
  "short questions the reader could ask next, one per line, each ending " +
  "with a question mark. Write no answers and nothing else.";

/** The prompt for one answer: the question the reader asked, and the
 * answer DocQA gave, which the reader has already read. */
export function suggestionPrompt(question: string, answer: string): string {
  return (
    "Here is a question a reader asked and the answer they got.\n\n" +
    `Question: ${question}\n\nAnswer: ${answer}\n\n` +
    "Write three follow-up questions they could ask next."
  );
}

// A list marker in front of a line: "1.", "2)", "-", "*" or "•".
const LIST_MARKER = /^(?:\d+[.)]|[-*•])\s*/;
// A label a model may put in front of a question.
const LABEL = /^question\s*\d*\s*:\s*/i;
// A letter or a digit in any language: a line without one asks nothing.
const WORD = /[\p{L}\p{N}]/u;

/** The same question, written with other capitals, spaces or a missing
 * question mark, gives the same key. */
function sameKey(question: string): string {
  return question
    .toLowerCase()
    .replace(/[\s?]+/g, " ")
    .trim();
}

/** The suggestions in a model's reply: lines that are short questions
 * with words in them, without list markers or labels, never the question
 * already asked, each once, at most SUGGESTION_COUNT. Anything else a model writes, such as
 * an answer it made up, is dropped. */
export function parseSuggestions(text: string, asked: string): string[] {
  const seen = new Set([sameKey(asked)]);
  const suggestions: string[] = [];
  for (const line of text.split("\n")) {
    const question = line
      .trim()
      .replace(LIST_MARKER, "")
      .replace(LABEL, "");
    const key = sameKey(question);
    if (
      !question.endsWith("?") ||
      !WORD.test(question) ||
      question.length > SUGGESTION_LIMIT ||
      seen.has(key)
    ) {
      continue;
    }
    seen.add(key);
    suggestions.push(question);
    if (suggestions.length === SUGGESTION_COUNT) {
      break;
    }
  }
  return suggestions;
}
