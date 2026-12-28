import { previewOf } from "../lib/citations.ts";
import type { Hit } from "../lib/types.ts";

/** The passages DocQA sent, best first, each with its number, its file
 * and heading, and the start of its text. The whole text opens below it.
 * Each card's id is the target of the answer's links: #passage-2 is the
 * second card. */
export function SourcePreviews({
  passages,
  cited,
}: {
  passages: Hit[];
  cited: number[];
}) {
  return (
    <section>
      <h2>Passages DocQA read</h2>
      <ol className="passages">
        {passages.map((passage, index) => {
          const number = index + 1;
          const preview = previewOf(passage.text);
          return (
            <li
              key={number}
              id={`passage-${number}`}
              className={cited.includes(number) ? "passage cited" : "passage"}
            >
              <p className="where">
                [{number}] <code>{passage.source}</code> · {passage.heading}
                {cited.includes(number) && <strong> · cited</strong>}
              </p>
              <p>{preview}</p>
              {preview !== passage.text && (
                <details>
                  <summary>Read the whole passage</summary>
                  <p>{passage.text}</p>
                </details>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
