// Fails the build if a client component imports this file: the token
// it reads must never reach the browser.
import "server-only";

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

/** Sends one request to DocQA's API, signed in with the server's token. */
export function callDocqa(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${setting("DOCQA_TOKEN")}`);
  const waitSeconds = Number(process.env.DOCQA_WAIT_SECONDS ?? WAIT_SECONDS);
  return fetch(`${setting("DOCQA_URL")}${path}`, {
    ...init,
    headers,
    signal: AbortSignal.timeout(waitSeconds * 1000),
  });
}
