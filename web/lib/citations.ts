// Turning the [1], [2] in an answer into links to the passages DocQA
// sent. The numbers follow python/src/docqa/generate.py: [1] is the first
// passage of the passages event, the best match.
import type { Hit } from "./types.ts";

/** One part of an answer: its own words, or one citation such as [2]
 * with the passage it names. passage is null when DocQA sent no passage
 * with that number: the model wrote a number it was never given. */
export type AnswerPart =
  | { kind: "text"; text: string }
  | { kind: "citation"; number: number; passage: Hit | null };

// A number in square brackets. The parentheses keep each citation in
// the pieces split gives back, between the words around it.
const CITATION = /(\[\d+\])/;

/** Cuts an answer into its words and its citations, in order. Call it on
 * the whole text so far, never on one piece of the stream: a citation
 * can arrive in two pieces, "[1" and "]". */
export function splitCitations(
  answer: string,
  passages: Hit[],
): AnswerPart[] {
  const parts: AnswerPart[] = [];
  const pieces = answer.split(CITATION);
  for (let index = 0; index < pieces.length; index++) {
    const piece = pieces[index];
    // split puts every match at an odd index, the words between at even.
    if (index % 2 === 1) {
      const number = Number(piece.slice(1, -1));
      parts.push({
        kind: "citation",
        number,
        passage: passages[number - 1] ?? null,
      });
    } else if (piece !== "") {
      parts.push({ kind: "text", text: piece });
    }
  }
  return parts;
}

/** The passage numbers the answer cites, each once, in the order they
 * first appear. A number DocQA never sent is left out. */
export function citedNumbers(parts: AnswerPart[]): number[] {
  const numbers: number[] = [];
  for (const part of parts) {
    if (
      part.kind === "citation" &&
      part.passage !== null &&
      !numbers.includes(part.number)
    ) {
      numbers.push(part.number);
    }
  }
  return numbers;
}

/** The start of a passage, short enough to read at a glance: whole words
 * up to about limit characters, then "…". A text that fits is kept as
 * it is. */
export function previewOf(text: string, limit = 160): string {
  if (text.length <= limit) {
    return text;
  }
  const cut = text.slice(0, limit);
  const lastSpace = cut.lastIndexOf(" ");
  return `${(lastSpace > 0 ? cut.slice(0, lastSpace) : cut).trimEnd()}…`;
}
