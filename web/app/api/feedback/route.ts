import { passOn } from "../../../lib/docqa.ts";

/** POST /api/feedback: a rating of one answer, sent on to DocQA's POST
 * /feedback with the server's token. The body names the answer by its id
 * alone; DocQA answers 404 for an id it did not give this token's user. */
export function POST(request: Request): Promise<Response> {
  return passOn("/feedback", request);
}
