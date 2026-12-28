import { docqaClient } from "../lib/docqa.ts";
import { AskBox } from "./ask-box.tsx";

// What a reader may read changes with every ingest and differs per token,
// so the page is made for each request, never once at build time.
export const dynamic = "force-dynamic";

export default async function Home() {
  const docqa = docqaClient();
  const me = await docqa.GET("/me");
  const list = await docqa.GET("/documents");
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
