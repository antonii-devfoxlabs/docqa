# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["ragas==0.4.4"]
# ///
"""Ragas's Faithfulness for the answers in evals/libraries/answers.json.

The lines above name this script's own libraries and its own Python: one
of the packages Ragas needs is not ready for Python 3.14 (30 December
2026). The judge is the model that a local server runs, such as
llama.cpp's."""

import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

# Ragas reports its use to its makers unless this is set before it loads.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

SAVED = Path(__file__).parents[2] / "evals" / "libraries"
SERVER = "http://127.0.0.1:9931/v1"


async def score_all(model: str) -> list[dict[str, Any]]:
    client = AsyncOpenAI(base_url=SERVER, api_key="no-key-needed")
    judge = llm_factory(model, client=client, temperature=0, max_tokens=2048)
    metric = Faithfulness(llm=judge)
    scored = []
    for item in json.loads((SAVED / "answers.json").read_text("utf-8")):
        try:
            statements = await metric._create_statements(
                item["question"], item["answer"]
            )
            context = "\n".join(item["passages"])
            found = (
                await metric._create_verdicts(statements, context)
                if statements
                else None
            )
        except Exception as error:
            print(f"no score: {item['question']}: {error}", file=sys.stderr)
            scored.append({"question": item["question"], "score": None})
            continue
        score = metric._compute_score(found) if found else math.nan
        claims = [
            {"claim": one.statement, "verdict": one.verdict}
            for one in (found.statements if found else [])
        ]
        scored.append(
            {
                "question": item["question"],
                "score": None if math.isnan(score) else score,
                "claims": claims,
            }
        )
        print(f"{score:.2f}  {item['question']}", flush=True)
    return scored


def main() -> None:
    model = sys.argv[1]
    scored = asyncio.run(score_all(model))
    name = model.split("/")[-1].lower().split("-gguf")[0]
    path = SAVED / f"ragas-{name}.json"
    path.write_text(
        json.dumps(scored, indent=1, ensure_ascii=False) + "\n", "utf-8"
    )


if __name__ == "__main__":
    main()
