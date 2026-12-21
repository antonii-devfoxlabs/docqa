"""Record the embedding model's gap scores for the workshop talk in
talk_scores.json. The tests read them instead of loading the model, so
they need no 220 MB download. Run it again when the talk, the model or
WINDOW changes:

    uv run python tests/record_scores.py
"""

import json
from pathlib import Path

from docqa.ingest import WINDOW, gap_scores, sentences, to_markdown

TESTS = Path(__file__).parent
TALK = TESTS.parent.parent / "documents" / "workshop-live-qa.md"

body = to_markdown(TALK).partition("\n")[2]
parts = sentences(body)
recorded = {"window": WINDOW, "text": " ".join(parts)}
recorded["scores"] = gap_scores(parts)
path = TESTS / "talk_scores.json"
path.write_text(
    json.dumps(recorded, indent=1, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(f"{len(parts) - 1} scores saved in {path.name}")
