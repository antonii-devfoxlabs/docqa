import { noReply, streamDocqa } from "../../../../lib/docqa.ts";

/** POST /api/ask/stream: the browser's question, sent on to DocQA's POST
 * /ask/stream with the server's token. The events pass through as they
 * arrive, unread. A refusal comes before any event, as JSON with its own
 * status, and is passed on as it is. */
export async function POST(request: Request): Promise<Response> {
  let reply: Response;
  try {
    reply = await streamDocqa(
      "/ask/stream",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: await request.text(),
      },
      request.signal,
    );
  } catch (error) {
    // The browser left before DocQA answered: nobody reads this reply.
    if (request.signal.aborted) {
      return new Response(null, { status: 204 });
    }
    return noReply(error);
  }
  if (!reply.ok || reply.body === null) {
    return new Response(await reply.text(), {
      status: reply.status,
      headers: { "Content-Type": "application/json" },
    });
  }
  return new Response(reply.body, {
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache",
      "X-Accel-Buffering": "no",
    },
  });
}
