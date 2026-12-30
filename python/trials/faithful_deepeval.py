# /// script
# requires-python = ">=3.10"
# dependencies = ["deepeval==4.3.7"]
# ///
"""DeepEval's Faithfulness for the answers in evals/libraries/answers.json.

The lines above name this script's own libraries. uv run installs them
apart from DocQA's, because the two need different versions of click. The
judge is the model that a local server runs, such as llama.cpp's."""

import json
import os
import sys
from pathlib import Path

# DeepEval reports its use to its makers unless this is set before it
# loads.
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
# It gives up on a call after a minute and a half. A local judge may need
# longer.
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "600"

from deepeval.metrics import FaithfulnessMetric
from deepeval.models import LocalModel
from deepeval.test_case import LLMTestCase

SAVED = Path(__file__).parents[2] / "evals" / "libraries"
SERVER = "http://127.0.0.1:9931/v1"
LONGEST = 1500


def main() -> None:
    model = sys.argv[1]
    answers = json.loads((SAVED / "answers.json").read_text("utf-8"))
    judge = LocalModel(
        model=model,
        base_url=SERVER,
        api_key="no-key-needed",
        # A small model can talk on after its JSON, without end. So the
        # server lets it write one JSON object and no more than LONGEST.
        generation_kwargs={
            "max_tokens": LONGEST,
            "response_format": {"type": "json_object"},
        },
    )
    scored = []
    for item in answers:
        metric = FaithfulnessMetric(
            model=judge, include_reason=False, async_mode=False
        )
        case = LLMTestCase(
            input=item["question"],
            actual_output=item["answer"],
            retrieval_context=item["passages"],
        )
        try:
            score = metric.measure(case, _show_indicator=False)
        except Exception as error:
            print(f"no score: {item['question']}: {error}", file=sys.stderr)
            scored.append({"question": item["question"], "score": None})
            continue
        claims = [
            {"claim": claim, "verdict": str(found.verdict.value)}
            for claim, found in zip(
                metric.claims, metric.verdicts, strict=False
            )
        ]
        scored.append(
            {
                "question": item["question"],
                "score": score,
                # The judge reads these in place of the passages.
                "truths": metric.truths,
                "claims": claims,
            }
        )
        print(f"{score:.2f}  {item['question']}", flush=True)
    name = model.split("/")[-1].lower().split("-gguf")[0]
    path = SAVED / f"deepeval-{name}.json"
    path.write_text(
        json.dumps(scored, indent=1, ensure_ascii=False) + "\n", "utf-8"
    )


if __name__ == "__main__":
    main()
