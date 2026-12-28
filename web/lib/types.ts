// The replies the page reads, named from the types that
// lib/docqa-api.ts makes from openapi.json (npm run contract).
import type { components } from "./docqa-api.ts";

type Schemas = components["schemas"];

export type DocqaDocument = Schemas["Document"];
export type AskRequest = Schemas["AskRequest"];
export type Answer = Schemas["AskResponse"];
export type Problem = Schemas["Problem"];
