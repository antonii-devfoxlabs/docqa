import { docqaClient, noReply } from "../lib/docqa.ts";
import type { Problem } from "../lib/types.ts";
import { AskBox } from "./ask-box.tsx";

// What a reader may read changes with every ingest and differs per token,
// so the page is made for each request, never once at build time.
export const dynamic = "force-dynamic";

export default async function Home() {
  const docqa = docqaClient();
  let me;
  let list;
  try {
    me = await docqa.GET("/me");
    list = await docqa.GET("/documents");
  } catch (error) {
    // No reply at all: DocQA is not running, or it is too slow. noReply
    // gives the same 502 or 504 the server routes give; any other error
    // is this server's own, and it throws it on.
    const refusal = noReply(error);
    const problem: Problem = await refusal.json();
    return (
      <main>
        <h1>DocQA</h1>
        <p role="alert">
          {refusal.status}: {problem.detail}
        </p>
        <p>Once DocQA is running, reload this page.</p>
      </main>
    );
  }
  return (
    <main>
      <h1>DocQA</h1>
      {me.data && (
        <p>
          Asking as {me.data.name} ({me.data.reader})
        </p>
      )}
      <AskBox />
      <h2>Documents you may read</h2>
      {list.error && (
        <p role="alert">
          {list.response.status}: {list.error.detail}
        </p>
      )}
      {list.data?.length === 0 && (
        <p className="declined">
          None yet: DocQA holds no document that you may read.
        </p>
      )}
      <ul>
        {(list.data ?? []).map((document) => (
          <li key={document.name}>
            {document.title} <code>{document.name}</code>
          </li>
        ))}
      </ul>
    </main>
  );
}
