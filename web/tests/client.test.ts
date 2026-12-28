import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { Server } from "node:http";
import type { AddressInfo } from "node:net";
import { after, before, test } from "node:test";
import { docqaClient } from "../lib/docqa.ts";

// A stand-in for DocQA on a free port: it answers every request with the
// status and body a test sets, and keeps the path and the token it got.
let reply = { status: 200, body: "[]" };
let seen = { path: "", authorization: "" };
let fakeDocqa: Server;

before(async () => {
  fakeDocqa = createServer((request, response) => {
    seen = {
      path: request.url ?? "",
      authorization: request.headers.authorization ?? "",
    };
    response.writeHead(reply.status, { "Content-Type": "application/json" });
    response.end(reply.body);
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

test("the typed client asks DocQA with the server's token", async () => {
  reply = {
    status: 200,
    body: '[{"name": "lamp-shades.md", "title": "Lamp shades", "passages": 3}]',
  };
  const { data, error } = await docqaClient().GET("/documents");
  assert.equal(seen.path, "/documents");
  assert.equal(seen.authorization, "Bearer dq_server_token");
  assert.equal(error, undefined);
  assert.deepEqual(data, [
    { name: "lamp-shades.md", title: "Lamp shades", passages: 3 },
  ]);
});

test("a refusal comes back as error, with DocQA's sentence", async () => {
  reply = { status: 401, body: '{"detail": "Unknown or ended token"}' };
  const { data, error, response } = await docqaClient().GET("/me");
  assert.equal(data, undefined);
  assert.equal(response.status, 401);
  assert.deepEqual(error, { detail: "Unknown or ended token" });
});

test("a path parameter is put into the path", async () => {
  reply = {
    status: 200,
    body: '{"name": "lamp-shades.md", "title": "Lamp shades", "passages": 3}',
  };
  await docqaClient().GET("/documents/{name}", {
    params: { path: { name: "lamp-shades.md" } },
  });
  assert.equal(seen.path, "/documents/lamp-shades.md");
});
