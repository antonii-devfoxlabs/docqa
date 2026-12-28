import { passOn } from "../../../lib/docqa.ts";

/** POST /api/ask: the browser's question, sent on to DocQA's POST /ask
 * with the server's token. DocQA's status and body come back as they are,
 * its 422 for a bad question and its 503 for a model without a key too. */
export function POST(request: Request): Promise<Response> {
  return passOn("/ask", request);
}
