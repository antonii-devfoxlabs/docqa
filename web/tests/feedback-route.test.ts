import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { Server } from "node:http";
import type { AddressInfo } from "node:net";
import { after, before, test } from "node:test";
import { POST } from "../app/api/feedback/route.ts";

// A stand-in for DocQA: it answers with the status and body a test sets,
// and keeps the path, token and body the route sent it.
let reply = { status: 200, body: "{}" };
let seen = { url: "", authorization: "", body: "" };
let fakeDocqa: Server;

before(async () => {
  fakeDocqa = createServer((request, response) => {
    let body = "";
    request.on("data", (chunk) => (body += chunk));
    request.on("end", () => {
      seen = {
        url: `${request.method} ${request.url}`,
        authorization: request.headers.authorization ?? "",
        body,
      };
      response.writeHead(reply.status, {
        "Content-Type": "application/json",
      });
      response.end(reply.body);
    });
  });
  await new Promise<void>((done) => fakeDocqa.listen(0, "127.0.0.1", done));
  const { port } = fakeDocqa.address() as AddressInfo;
  process.env.DOCQA_URL = `http://127.0.0.1:${port}`;
  process.env.DOCQA_TOKEN = "dq_server_token";
});

after(() => {
  fakeDocqa.closeAllConnections();
  fakeDocqa.close();
});

function rateFromBrowser(body: string): Request {
  return new Request("http://localhost:3000/api/feedback", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: "Bearer dq_someone_else",
    },
    body,
  });
}

test("a rating goes to DocQA's POST /feedback with the server's token", async () => {
  const rated = '{"answer_id":"4f1c","rating":"down","note":"Wrong size."}';
  reply = { status: 200, body: rated };
  const response = await POST(rateFromBrowser(rated));
  assert.equal(seen.url, "POST /feedback");
  assert.equal(seen.authorization, "Bearer dq_server_token");
  assert.equal(seen.body, rated);
  assert.equal(response.status, 200);
  assert.equal(await response.text(), rated);
});

test("DocQA's 404 for an answer it does not know comes back as it is", async () => {
  reply = { status: 404, body: '{"detail":"No such answer"}' };
  const response = await POST(
    rateFromBrowser('{"answer_id":"old","rating":"up"}'),
  );
  assert.equal(response.status, 404);
  assert.deepEqual(await response.json(), { detail: "No such answer" });
});
