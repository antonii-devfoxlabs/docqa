import type { AnswerPart } from "../lib/citations.ts";

/** The answer, each citation drawn as a link, a mark or text. linked is
 * false when DocQA counted no source, as for an answer that declined:
 * its numbers cite nothing, so none of them is a link. */
export function CitedAnswer({
  parts,
  linked,
}: {
  parts: AnswerPart[];
  linked: boolean;
}) {
  return (
    <p className="answer">
      {parts.map((part, index) => {
        if (part.kind === "text") {
          return part.text;
        }
        const label = `[${part.number}]`;
        if (part.passage === null) {
          return (
            <mark
              key={index}
              className="citation missing"
              title={`DocQA sent no passage ${part.number}`}
            >
              {label}
            </mark>
          );
        }
        if (!linked) {
          return label;
        }
        return (
          <a
            key={index}
            className="citation"
            href={`#passage-${part.number}`}
            title={`${part.passage.source}: ${part.passage.heading}`}
            // A title shows only under a mouse. A screen reader reads
            // aria-label instead, so the link names its passage there.
            aria-label={`Passage ${part.number}: ${part.passage.source}`}
          >
            {label}
          </a>
        );
      })}
    </p>
  );
}
