import type { AnswerPart } from "../lib/citations.ts";

/** The answer, with each citation drawn by what it can do. linked is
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
    <p>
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
          >
            {label}
          </a>
        );
      })}
    </p>
  );
}
