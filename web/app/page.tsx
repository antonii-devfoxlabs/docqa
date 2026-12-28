import { callDocqa } from "../lib/docqa.ts";
import type { DocqaDocument } from "../lib/types.ts";
import { AskBox } from "./ask-box.tsx";

// What a reader may read changes with every ingest and differs per token,
// so the page is made for each request, never once at build time.
export const dynamic = "force-dynamic";

export default async function Home() {
  const reply = await callDocqa("/documents");
  const documents: DocqaDocument[] = reply.ok ? await reply.json() : [];
  return (
    <main>
      <h1>DocQA</h1>
      <AskBox />
      <h2>Documents you may read</h2>
      {!reply.ok && <p role="alert">DocQA answered {reply.status}</p>}
      <ul>
        {documents.map((document) => (
          <li key={document.name}>
            {document.title} <code>{document.name}</code>
          </li>
        ))}
      </ul>
    </main>
  );
}
