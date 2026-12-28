// What the page says when a request goes wrong: one sentence for a
// person, whatever shape the trouble came in.

/** The sentence for a reply that is not OK, from its status and its body
 * as text. DocQA's own refusals send {"detail": "a sentence"}. The 422
 * that FastAPI writes when a body breaks its request model sends
 * {"detail": [...]}, one item for each field that is wrong. And a server
 * that broke may send an HTML page, or nothing at all. */
export function problemText(status: number, body: string): string {
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return `${status}: the server sent no explanation`;
  }
  if (
    typeof parsed !== "object" ||
    parsed === null ||
    !("detail" in parsed)
  ) {
    return `${status}: the server sent no explanation`;
  }
  const detail = parsed.detail;
  if (typeof detail === "string") {
    return `${status}: ${detail}`;
  }
  if (Array.isArray(detail)) {
    return `${status}: ${detail.map(fieldText).join("; ")}`;
  }
  return `${status}: the server sent no explanation`;
}

/** One item of FastAPI's list: where the value is, such as ["body",
 * "question"], and what is wrong with it. The "body" in front says only
 * that the field is in the request's body, so it is left out. */
function fieldText(item: unknown): string {
  if (
    typeof item !== "object" ||
    item === null ||
    !("loc" in item) ||
    !("msg" in item) ||
    !Array.isArray(item.loc)
  ) {
    return "a value is not allowed";
  }
  const where = item.loc.filter((part) => part !== "body").join(".");
  return `${where}: ${item.msg}`;
}

/** The sentence for a request that got no reply at all. fetch throws a
 * TypeError when nothing answers, and in the browser that is the page's
 * own server: the browser talks to no other. A connection that breaks
 * once the answer has started is the box's to name, not this. */
export function failureText(error: unknown): string {
  if (error instanceof TypeError) {
    return "No reply from the page's server: is npm run dev still running?";
  }
  if (error instanceof Error) {
    return `Something went wrong in the page: ${error.message}`;
  }
  return "Something went wrong in the page";
}

/** True when the reader cancelled the request with its AbortController:
 * fetch, and the stream's reader, then throw an error named AbortError. */
export function wasCancelled(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}
