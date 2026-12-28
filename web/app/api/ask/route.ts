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
    // at all (502 Bad Gateway). Either way this server is fine.
    if (error instanceof Error && error.name === "TimeoutError") {
      return Response.json(
        { detail: "DocQA took too long; the first question loads its models" },
        { status: 504 },
      );
    }
    return Response.json(
      { detail: "DocQA does not answer: is uv run docqa serve running?" },
      { status: 502 },
    );
  }
  return new Response(await reply.text(), {
    status: reply.status,
    headers: { "Content-Type": "application/json" },
  });
}
