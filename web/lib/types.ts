// The two replies the page reads, written by hand from openapi.json.
// Lesson 2.13.2 makes them from the contract instead, so they cannot
// drift from it.

export interface DocqaDocument {
  name: string;
  title: string;
  passages: number;
}

export interface Answer {
  question: string;
  model: string;
  answer: string;
  sources: string[];
  cached: boolean;
}
