// The replies the page reads, named from the types that
// lib/docqa-api.ts makes from openapi.json (npm run contract).
import type { components } from "./docqa-api.ts";

type Schemas = components["schemas"];

export type DocqaDocument = Schemas["Document"];
export type AskRequest = Schemas["AskRequest"];
export type Answer = Schemas["AskResponse"];
export type Problem = Schemas["Problem"];
// A rating of one answer, and the rating as DocQA kept it.
export type FeedbackRequest = Schemas["FeedbackRequest"];
export type Rating = FeedbackRequest["rating"];
export type Rated = Schemas["Rated"];
// One passage DocQA found: its file, heading, text and score.
export type Hit = Schemas["Hit"];

// The data of the events of POST /ask/stream. openapi-typescript types
// the stream itself as unknown, but the contract keeps each event's data
// as a schema of its own.
export type Piece = Schemas["Piece"];
export type Finished = Schemas["Finished"];
export type Failed = Schemas["Failed"];
// The models DocQA may answer with: the same list in every reply.
export type Model = Finished["model"];
