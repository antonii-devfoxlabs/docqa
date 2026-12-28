import { callDocqa } from "../../../lib/docqa.ts";

/** POST /api/ask: the browser's question, sent on to DocQA's POST /ask
 * with the server's token. DocQA's status and body come back as they are,
 * its 422 for a bad question and its 503 for a model without a key too. */
export async function POST(request: Request): Promise<Response> {
  let reply: Response;
  try {
    reply = await callDocqa("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: await request.text(),
    });
  } catch (error) {
    // No reply from DocQA: too slow (504 Gateway Timeout), or not there
    // at all (502 Bad Gateway). Any other error is this server's own,
    // such as a missing setting, and goes on to the terminal.
    if (tooSlow(error)) {
      return Response.json(
        { detail: "DocQA was too slow; the first question loads its models" },
        { status: 504 },
      );
    }
    if (error instanceof TypeError) {
      return Response.json(
        { detail: "DocQA does not answer: is uv run docqa serve running?" },
        { status: 502 },
      );
    }
    throw error;
  }
  return new Response(await reply.text(), {
    status: reply.status,
    headers: { "Content-Type": "application/json" },
  });
}

/** Our own wait ends with a TimeoutError. Node's fetch also stops waiting
 * after 300 seconds, whatever the wait, with this code in its cause. */
function tooSlow(error: unknown): boolean {
  if (!(error instanceof Error)) {
    return false;
  }
  const cause = error.cause as { code?: string } | undefined;
  return (
    error.name === "TimeoutError" || cause?.code === "UND_ERR_HEADERS_TIMEOUT"
  );
}
