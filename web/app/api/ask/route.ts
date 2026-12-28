import { callDocqa, noReply } from "../../../lib/docqa.ts";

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
    return noReply(error);
  }
  return new Response(await reply.text(), {
    status: reply.status,
    headers: { "Content-Type": "application/json" },
  });
}
