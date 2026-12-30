"""docqa tune-search and docqa tune-reranker: what one batch looks like,
and real training on models small enough to build in a test."""

import json
import random
import sys
import zlib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from helpers import read_all
from sentence_transformers import CrossEncoder, SentenceTransformer

from docqa.cli import main
from docqa.compare import SettingScores
from docqa.pairs import Pair, load_pairs, save_pairs
from docqa.search import words
from docqa.tune_search import (
    HARD,
    LABELS,
    SCORES,
    Lesson,
    Line,
    batch_loss,
    batches,
    left_out,
    lessons,
    reranker_lines,
    tune_embedding,
    tune_reranker,
)

PAIRS = [
    Pair("How long?", "a", 0.9, {"b": 0.8, "c": 0.0}),
    Pair("How wide?", "b", 0.7, {"a": 0.1, "c": 0.2}),
    Pair("Why?", "c", 0.02, {"a": 0.3, "b": 0.1}),
]
WORDS = 512


def marks(text: str) -> torch.Tensor:
    """Which of WORDS places the text's words fall on: the same word always
    falls on the same one."""
    row = torch.zeros(WORDS)
    for word in words(text):
        row[zlib.crc32(word.encode()) % WORDS] = 1
    return row


class SmallEmbedding(torch.nn.Module):
    """An embedding model of one table: a text's vector is the sum of the
    rows of its words."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.table = torch.nn.Linear(WORDS, 16, bias=False)
        self.prompts: dict[str, str] = {"query": "", "document": ""}
        self.read: list[str] = []

    def preprocess(self, texts: list[str]) -> torch.Tensor:
        self.read += texts
        return torch.stack([marks(text) for text in texts])

    def forward(self, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"sentence_embedding": self.table(rows)}

    def encode_document(self, texts: list[str]) -> Any:
        with torch.no_grad():
            rows = torch.stack([marks(text) for text in texts])
            return self.table(rows).numpy()

    encode_query = encode_document

    def save_pretrained(self, folder: str) -> None:
        Path(folder).mkdir()


class SmallReranker(torch.nn.Module):
    """A reranker of one table that reads the words the question and the
    passage share."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.table = torch.nn.Linear(WORDS, 1)

    @property
    def model(self) -> Callable[..., Any]:
        return lambda pairs: SimpleNamespace(logits=self.table(pairs))

    def tokenizer(
        self, questions: list[str], texts: list[str], **_: Any
    ) -> dict[str, torch.Tensor]:
        shared = [
            marks(question) * marks(text)
            for question, text in zip(questions, texts, strict=True)
        ]
        return {"pairs": torch.stack(shared)}

    def predict(
        self, pairs: list[tuple[str, str]], activation_fn: Any = None
    ) -> list[float]:
        if not pairs:
            return []
        with torch.no_grad():
            features = self.tokenizer(
                [question for question, _ in pairs],
                [text for _, text in pairs],
            )
            scores = torch.sigmoid(self.table(features["pairs"]))[:, 0]
        return [float(score) for score in scores]

    def save_pretrained(self, folder: str) -> None:
        Path(folder).mkdir()


def test_the_second_look_decides_what_is_learned_and_what_is_right() -> None:
    texts = ["text a", "text b", "text c"]
    checked = lessons(PAIRS, texts)
    assert [lesson.question for lesson in checked] == [
        "How long?",
        "How wide?",
    ]
    assert checked[0].right == {"a", "b"}
    unchecked = lessons(PAIRS, texts, look=False)
    assert len(unchecked) == 3
    assert unchecked[0].right == {"a"}


def test_a_right_passage_of_another_question_is_left_out() -> None:
    batch = [
        Lesson("How long?", "", "a", frozenset({"a", "b"})),
        Lesson("How wide?", "", "b", frozenset({"b"})),
        Lesson("How long is it?", "", "a", frozenset({"a"})),
    ]
    assert left_out(batch).tolist() == [
        [False, True, True],
        [False, False, False],
        [True, False, False],
    ]


def test_the_loss_is_small_when_every_question_is_near_its_passage() -> None:
    near = torch.eye(2)
    nobody = torch.zeros(2, 2, dtype=torch.bool)
    right = batch_loss(near, near, nobody, scale=20)
    wrong = batch_loss(near, near.flip(0), nobody, scale=20)
    assert float(right) == pytest.approx(0, abs=1e-6)
    assert float(wrong) == pytest.approx(20, abs=1e-3)
    # A question with no other passage left has nothing to get wrong.
    alone = batch_loss(near, near.flip(0), ~torch.eye(2).bool(), scale=20)
    assert float(alone) == 0


def test_training_brings_a_question_nearer_to_its_passage() -> None:
    model = SmallEmbedding()
    model.prompts = {"query": "query: ", "document": "passage: "}
    learned = lessons(
        PAIRS, ["Sixty days.", "Forty centimetres.", "Because."], look=False
    )
    losses = list(
        tune_embedding(
            cast(SentenceTransformer, model), learned, rate=0.01, rounds=20
        )
    )
    assert losses[-1] < losses[0]
    assert not model.training
    # The prompts the model was made with stand in front of both texts.
    assert {text.split(" ")[0] for text in model.read} == {
        "query:",
        "passage:",
    }


def test_labels_leave_out_what_answers_and_scores_keep_it() -> None:
    texts = {"a": "A", "b": "B", "c": "C"}
    by_label = reranker_lines(PAIRS, texts, LABELS)
    assert [(line.text, line.target) for line in by_label] == [
        ("A", 1.0),
        ("C", 0.0),
        ("B", 1.0),
        ("A", 0.0),
        ("C", 0.0),
    ]
    by_score = reranker_lines(PAIRS, texts, SCORES)
    assert [(line.text, line.target) for line in by_score][:3] == [
        ("A", 0.9),
        ("B", 0.8),
        ("C", 0.0),
    ]
    unchecked = reranker_lines(PAIRS, texts, LABELS, look=False)
    assert len(unchecked) == 9


def test_only_the_nearest_others_are_learned() -> None:
    others = {f"p{number}": 0.0 for number in range(HARD + 3)}
    texts = {name: name for name in ["own", *others]}
    lines = reranker_lines([Pair("Why?", "own", 0.9, others)], texts)
    assert [line.text for line in lines] == [
        "own",
        *(f"p{number}" for number in range(HARD)),
    ]


def test_a_batch_holds_texts_of_a_similar_length() -> None:
    lines = [
        Line(f"Question {number}", "x" * number, 0.0) for number in range(100)
    ]
    first = batches(lines, random.Random(0))
    spans = sorted(
        (len(group[0].text), len(group[-1].text)) for group in first
    )
    assert spans == [(0, 31), (32, 63), (64, 95), (96, 99)]
    assert sorted(
        line.question for group in first for line in group
    ) == sorted(line.question for line in lines)
    orders = {
        tuple(len(group[0].text) for group in batches(lines, one))
        for one in map(random.Random, range(5))
    }
    assert len(orders) > 1


def test_a_reranker_learns_the_scores_it_is_given() -> None:
    model = SmallReranker()
    texts = {"a": "It is long.", "b": "It is wide.", "c": "No reason."}
    lines = reranker_lines(PAIRS, texts, look=False)
    losses = list(
        tune_reranker(cast(CrossEncoder, model), lines, rate=0.05, rounds=30)
    )
    assert losses[-1] < losses[0]
    yes, no = model.predict(
        [("How long?", "It is long."), ("Why?", "It is long.")]
    )
    assert yes > no


@pytest.fixture
def shop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> list[str]:
    """The small models in place of the real ones, two pairs, two cases,
    and the arguments both commands share."""
    monkeypatch.setattr(
        "docqa.embed.load_model", lambda name="": SmallEmbedding()
    )
    monkeypatch.setattr(
        "docqa.rerank.load_reranker",
        lambda name="", device=None: SmallReranker(),
    )
    monkeypatch.setattr("docqa.cli.read_store", lambda _: read_all(documents))
    pairs = tmp_path / "pairs.json"
    save_pairs(
        pairs,
        [
            Pair(
                "Can I send a mug back?",
                "returns-policy.md: Returns policy",
                0.9,
                {"gift-cards.md: Gift cards": 0.0},
            ),
            Pair(
                "How long is a gift card good for?",
                "gift-cards.md: Gift cards",
                0.9,
                {"returns-policy.md: Returns policy": 0.6},
            ),
        ],
    )
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "Is there a gift card?",
                    "kind": "plain",
                    "passages": [
                        {"source": "gift-cards.md", "heading": "Gift cards"}
                    ],
                    "must": [],
                },
                {
                    "question": "What does delivery to Spain cost?",
                    "kind": "plain",
                    "passages": [
                        {
                            "source": "shipping.html",
                            "heading": "Delivery charges",
                        }
                    ],
                    "must": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    return [
        str(pairs),
        "--cases",
        str(cases),
        "--documents",
        str(documents),
    ]


def printed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *arguments: str,
) -> list[str]:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()
    return capsys.readouterr().out.splitlines()


def test_tune_search_prints_every_round_and_the_old_vectors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shop: list[str],
    tmp_path: Path,
) -> None:
    out = tmp_path / "model"
    lines = printed(
        monkeypatch,
        capsys,
        *["tune-search", *shop, "--seeds", "2", "--save", str(out)],
    )
    assert lines[0].endswith(
        "2 questions to learn from, 2 cases, 1 about a new passage"
    )
    assert [line[:20].strip() for line in lines[3:9]] == [
        "not trained",
        "seed 0, round 1",
        "seed 0, round 2",
        "seed 1, round 1",
        "seed 1, round 2",
        "old passage vectors",
    ]
    assert lines[-1] == f"saved: {out}"
    assert out.is_dir()


def test_tune_reranker_prints_e5_and_the_big_one_too(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shop: list[str],
) -> None:
    lines = printed(
        monkeypatch, capsys, "tune-reranker", *shop, "--by", "scores"
    )
    assert "4 lines to learn from, by scores" in lines[0]
    # One passage answers a question beside its own: the last column
    # counts how often the model still says so.
    assert lines[2].endswith("also right, 1")
    assert lines[4].split()[-1] == "1"
    assert [line[:16].strip() for line in lines[3:7]] == [
        "E5 alone",
        "DocQA's reranker",
        "not trained",
        "seed 0, round 1",
    ]


@pytest.mark.parametrize("command", ["tune-search", "tune-reranker"])
def test_training_needs_a_round_a_seed_and_a_rate(
    monkeypatch: pytest.MonkeyPatch, shop: list[str], command: str
) -> None:
    for option in ("--rounds", "--seeds", "--rate"):
        with pytest.raises(SystemExit, match="start at 1"):
            monkeypatch.setattr(
                sys, "argv", ["docqa", command, *shop, option, "0"]
            )
            main()


def test_the_old_vectors_are_the_ones_from_before(
    monkeypatch: pytest.MonkeyPatch,
    shop: list[str],
) -> None:
    """The last line searches the vectors made before the training, not
    the ones the trained model made."""
    seen: list[list[list[float]]] = []

    def scores(
        name: str, cases: Any, lists: Any, vectors: int
    ) -> SettingScores:
        frame = sys._getframe(1)
        seen.append(frame.f_locals["index"].vectors)
        return SettingScores(
            name, 0, 0, 0, 0, 0, vectors, [0] * len(cases), [0] * len(cases)
        )

    monkeypatch.setattr("docqa.compare.score_setting", scores)
    monkeypatch.setattr(sys, "argv", ["docqa", "tune-search", *shop])
    main()
    before, first, second, old = seen
    assert old == before
    assert first != before
    assert second != first


def test_make_scores_each_draft_and_leaves_out_near_copies(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shop: list[str],
    tmp_path: Path,
) -> None:
    group = "gift-cards.md: Gift cards"
    drafts = [
        {"question": text, "wanted": "text", "group": group, "writer": "t"}
        for text in (
            "Is there a gift card?",
            "For how many years does a card stay valid?",
        )
    ]
    path = tmp_path / "drafts.json"
    path.write_text(json.dumps(drafts), encoding="utf-8")
    out = tmp_path / "made.json"
    pairs, _, cases, _, documents = shop
    lines = printed(
        monkeypatch,
        capsys,
        *["pairs", str(out), "--make", str(path), "--test", cases],
        *["--documents", documents, "--each"],
    )
    assert lines[0] == "1 drafts nearly copy a question used for checking"
    [pair] = load_pairs(out)
    assert pair.question == drafts[1]["question"]
    assert pair.passage == group
    assert group not in pair.others
    assert len(pair.others) in (9, 10)


def test_pairs_says_what_is_wrong_with_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["docqa", "pairs", str(broken)])
    with pytest.raises(SystemExit, match="is not a file of pairs"):
        main()
    monkeypatch.setattr(sys, "argv", ["docqa", "pairs", "none.json"])
    with pytest.raises(SystemExit, match="cannot read none.json"):
        main()
