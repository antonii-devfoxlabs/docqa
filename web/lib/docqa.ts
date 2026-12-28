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

/** Sends one request to DocQA, signed in with the server's token. */
function signedIn(request: Request): Promise<Response> {
  const headers = new Headers(request.headers);
  headers.set("Authorization", `Bearer ${setting("DOCQA_TOKEN")}`);
  const waitSeconds = Number(process.env.DOCQA_WAIT_SECONDS ?? WAIT_SECONDS);
  return fetch(
    new Request(request, {
      headers,
      signal: AbortSignal.timeout(waitSeconds * 1000),
    }),
  );
}

/** Sends one request to DocQA's API as it is, for code that passes the
 * reply on unread, such as the server route. */
export function callDocqa(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  return signedIn(new Request(`${setting("DOCQA_URL")}${path}`, init));
}

/** A client typed from openapi.json: TypeScript checks each path, each
 * body and each field read from a reply against DocQA's contract. */
export function docqaClient() {
  return createClient<paths>({
    baseUrl: setting("DOCQA_URL"),
    fetch: signedIn,
  });
}
