// Fails the build if a client component imports this file: the token
// it reads must never reach the browser.
import "server-only";
import createClient from "openapi-fetch";
import type { paths } from "./docqa-api.ts";

// Neither name starts with NEXT_PUBLIC_, so Next.js keeps both values on
// the server and never puts them in the code it sends to the browser.
function setting(name: string): string {
  const value = process.env[name];
  if (value === undefined || value === "") {
    throw new Error(`${name} is not set: copy .env.example to .env.local`);
  }
  return value;
}

// How long to wait for DocQA's reply. The first question after docqa
// serve starts loads the models, which can take minutes; past this the
// request is given up, with an error named TimeoutError. Node's fetch
// stops waiting after 300 seconds anyway, so more than 300 changes
// nothing.
const WAIT_SECONDS = 240;

/** A copy of the request with the server's token, stopped by signal. */
function withToken(request: Request, signal: AbortSignal): Request {
  const headers = new Headers(request.headers);
  headers.set("Authorization", `Bearer ${setting("DOCQA_TOKEN")}`);
  return new Request(request, { headers, signal });
}

/** Sends one request to DocQA, signed in with the server's token. */
function signedIn(request: Request): Promise<Response> {
  const waitSeconds = Number(process.env.DOCQA_WAIT_SECONDS ?? WAIT_SECONDS);
  return fetch(withToken(request, AbortSignal.timeout(waitSeconds * 1000)));
}

/** Sends one request to DocQA's API as it is, for code that passes the
 * reply on unread, such as the server route. */
export function callDocqa(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  return signedIn(new Request(`${setting("DOCQA_URL")}${path}`, init));
}

/** Sends the browser's JSON body on to one of DocQA's POST routes with
 * the server's token, and passes DocQA's status and body back as they
 * are: its 404, 422 and 503 too. The browser never sees the token. */
export async function passOn(
  path: string,
  request: Request,
): Promise<Response> {
  let reply: Response;
  try {
    reply = await callDocqa(path, {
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

/** Opens one of DocQA's streams, such as POST /ask/stream, signed in
 * with the server's token. No time limit: an answer may take minutes,
 * and DocQA sends its status within 15 seconds, then a ping every 15.
 * leaving is the browser's own request signal: when it fires, this
 * request stops, even before DocQA has sent its status. */
export function streamDocqa(
  path: string,
  init: RequestInit,
  leaving: AbortSignal,
): Promise<Response> {
  const request = new Request(`${setting("DOCQA_URL")}${path}`, init);
  return fetch(withToken(request, leaving));
}

/** The reply to the browser when DocQA gave none: 504 Gateway Timeout
 * when it was too slow, 502 Bad Gateway when it is not there at all. Any
 * other error is this server's own, such as a missing setting, and is
 * thrown on to the terminal. */
export function noReply(error: unknown): Response {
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

/** A client typed from openapi.json: TypeScript checks each path, each
 * body and each field read from a reply against DocQA's contract. */
export function docqaClient() {
  return createClient<paths>({
    baseUrl: setting("DOCQA_URL"),
    fetch: signedIn,
  });
}
