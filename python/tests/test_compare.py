import math
from pathlib import Path
from typing import Any, cast

import pytest
from helpers import FakeReranker, read_all
from sentence_transformers import CrossEncoder, SentenceTransformer
from test_database import FakeModel, fake_model  # noqa: F401

from docqa import embed
from docqa import rerank as rerank_module
from docqa.compare import (
    DEFAULT,
    SETTINGS,
    Setting,
    better_worse,
    bm25_lists,
    meaning_lists,
    score_setting,
    search_lists,
    sign_test,
)
from docqa.evaluate import Case, Label
from docqa.ingest import CHILD_WORDS, Metadata, Passage
from docqa.search import FUSE_DEPTH, fuse

META = Metadata(title="", date="", author="", access="public")


def passage(source: str, heading: str) -> Passage:
    return Passage(source, heading, f"Text of {heading}.", META)


def case(question: str, *labels: tuple[str, str]) -> Case:
    return Case(
        question=question,
        kind="plain",
        reader="customer",
        passages=[Label(source, heading, "") for source, heading in labels],
        must=[],
    )


def test_every_default_setting_exists() -> None:
    assert all(name in SETTINGS for name in DEFAULT)
    # The steps DocQA took, then E5, then what it searches with now.
    assert DEFAULT[-2:] == ("e5", "rerank")


def test_the_settings_name_the_models_docqa_uses() -> None:
    # The names are written out in compare.py, so a model changed in
    # embed.py must be changed there too.
    assert SETTINGS["e5"].model == embed.MODEL
    assert SETTINGS["context"].model == embed.GRANITE


def test_every_search_by_meaning_names_its_model() -> None:
    for setting in SETTINGS.values():
        by_words = setting.search in ("keywords", "bm25")
        assert bool(setting.model) != by_words


def test_context_lines_only_for_children_of_the_usual_size() -> None:
    # Lines are saved per child: another size would replace DocQA's own.
    for setting in SETTINGS.values():
        if setting.context:
            assert setting.search in (
                "children",
                "hybrid",
                "rerank",
                "route",
                "rewrite",
                "multi-query",
                "hypothetical",
                "decompose",
                "multi-step",
                "tool",
                "tool-forced",
                "tool-first",
            )
            assert setting.size == CHILD_WORDS


def test_better_worse_leaves_out_cases_that_score_the_same() -> None:
    before = [1.0, 0.0, 0.5, 1.0, 0.0]
    after = [1.0, 1.0, 1.0, 0.0, 0.0]
    assert better_worse(before, after) == (2, 1)


def test_sign_test_matches_coin_tosses() -> None:
    # 8 better and 0 worse: chance gives that, or 0 and 8, 2 times in 256.
    assert sign_test(8, 0) == pytest.approx(2 / 256)
    assert sign_test(0, 8) == pytest.approx(2 / 256)
    # 13 against 6 of 19: the tails up to 6, both sides.
    tail = sum(math.comb(19, count) for count in range(7))
    assert sign_test(13, 6) == pytest.approx(2 * tail / 2**19)


def test_sign_test_of_an_even_split_or_no_change_is_1() -> None:
    assert sign_test(3, 3) == 1.0
    assert sign_test(0, 0) == 1.0


def test_score_setting_counts_a_missed_case_as_0() -> None:
    gift = passage("gift-cards.md", "How long a card lasts")
    post = passage("shipping.html", "Postage")
    spare = passage("faq.md", "Opening hours")
    cases = [
        case(
            "How long does a gift card last?",
            ("gift-cards.md", "How long a card lasts"),
        ),
        case("How much is postage?", ("shipping.html", "Postage")),
    ]
    lists = [[gift, spare], [spare, spare, spare, post]]
    scores = score_setting("test", cases, lists, 4)
    assert scores.found == 1
    # The second case's label is fourth: 0 at three, a quarter at ten.
    assert scores.case_recall == [1.0, 0.0]
    assert scores.recall == 0.5
    assert scores.case_reciprocal == [1.0, 0.25]
    assert scores.mrr == pytest.approx(0.625)
    assert scores.recall_deep == 1.0
    assert scores.vectors == 4


def test_keyword_setting_finds_the_returns_passage(tmp_path: Path) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    cases = [
        case(
            "How many days do I have to return an unused mug?",
            ("returns-policy.md", "Unused items"),
        )
    ]
    lists, vectors = search_lists(
        SETTINGS["keywords"], cases, passages, tmp_path
    )
    assert vectors == 0
    assert len(lists[0]) == 10
    assert "Unused items" in [found.heading for found in lists[0][:3]]


def test_bm25_setting_finds_exchanges_first(tmp_path: Path) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    cases = [
        case(
            "Can I swap a mug for one in a different colour?",
            ("returns-policy.md", "Exchanges"),
        )
    ]
    lists, vectors = search_lists(SETTINGS["bm25"], cases, passages, tmp_path)
    assert vectors == 0
    assert lists[0][0].heading == "Exchanges"


def test_the_bm25_setting_gives_a_customer_no_staff_passage(
    tmp_path: Path,
) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    cases = [
        case(
            "How many days of holiday do I get?",
            ("staff-handbook.md", "Holidays"),
        )
    ]
    [found], _ = search_lists(SETTINGS["bm25"], cases, passages, tmp_path)
    assert found
    assert all(passage.meta.access == "public" for passage in found)


def test_a_customer_never_gets_a_staff_passage(tmp_path: Path) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    holiday = case(
        "How many days of holiday do I get?",
        ("staff-handbook.md", "Holidays"),
    )
    staff = Case(
        holiday.question, "staff", "staff", holiday.passages, holiday.must
    )
    [customer_list], _ = search_lists(
        SETTINGS["keywords"], [holiday], passages, tmp_path
    )
    [staff_list], _ = search_lists(
        SETTINGS["keywords"], [staff], passages, tmp_path
    )
    assert all(found.meta.access == "public" for found in customer_list)
    assert any(found.meta.access == "staff" for found in staff_list)


@pytest.mark.usefixtures("fake_model")
def test_children_of_another_size_keep_their_own_vectors(
    tmp_path: Path,
) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    cases = [
        case("Can it come on Saturday?", ("shipping.html", "Delivery times"))
    ]
    vectors_folder = tmp_path / ".docqa" / "vectors"
    _, twenty = search_lists(SETTINGS["children"], cases, passages, tmp_path)
    _, forty = search_lists(
        SETTINGS["children-40"], cases, passages, tmp_path
    )
    # Bigger children: fewer of them, each in a file of its own.
    assert forty < twenty
    names = sorted(path.name for path in vectors_folder.iterdir())
    assert names == [
        "ibm-granite--granite-embedding-107m-multilingual.children-20.json",
        "ibm-granite--granite-embedding-107m-multilingual.children-40.json",
    ]


@pytest.mark.usefixtures("fake_model")
def test_context_setting_shares_the_vectors_search_reads(
    tmp_path: Path,
) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    cases = [
        case("Can it come on Saturday?", ("shipping.html", "Delivery times"))
    ]
    lists, vectors = search_lists(SETTINGS["e5"], cases, passages, tmp_path)
    assert vectors > 0
    assert len(lists[0]) == 10
    assert (
        tmp_path
        / ".docqa"
        / "vectors"
        / "intfloat--multilingual-e5-small.children.json"
    ).is_file()


@pytest.mark.usefixtures("fake_model")
def test_hybrid_setting_merges_e5_and_bm25(tmp_path: Path) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    cases = [
        case(
            "Can I swap a mug for one in a different colour?",
            ("returns-policy.md", "Exchanges"),
        )
    ]
    [merged], vectors = search_lists(
        SETTINGS["hybrid"], cases, passages, tmp_path
    )
    # It searches E5's vectors, the ones DocQA's own search reads.
    assert vectors > 0
    assert (
        tmp_path
        / ".docqa"
        / "vectors"
        / "intfloat--multilingual-e5-small.children.json"
    ).is_file()
    # The two searches hand over FUSE_DEPTH passages each, merged by
    # place; the first ten of the merged list are kept.
    [by_meaning], _ = meaning_lists(
        SETTINGS["e5"], cases, passages, tmp_path, FUSE_DEPTH
    )
    [by_words] = bm25_lists(cases, passages, FUSE_DEPTH)
    expected = fuse([by_meaning, by_words])[:10]
    assert merged == [passages[number - 1] for number, _ in expected]


@pytest.mark.usefixtures("fake_model")
def test_rerank_setting_sorts_e5_first_thirty_again(
    tmp_path: Path, fake_reranker: FakeReranker
) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    question = "Can I swap a mug for one in a different colour?"
    cases = [case(question, ("returns-policy.md", "Exchanges"))]
    [reranked], vectors = search_lists(
        SETTINGS["rerank"], cases, passages, tmp_path
    )
    assert vectors > 0
    # The reranker read E5's first 30 passages, and the first ten of its
    # order are kept.
    [by_meaning], _ = meaning_lists(
        SETTINGS["e5"], cases, passages, tmp_path, 30
    )
    read = [passages[number - 1] for number in by_meaning]
    assert len(fake_reranker.read) == 30
    scores = FakeReranker().predict(
        [(question, f"{found.heading}\n{found.text}") for found in read]
    )
    order = sorted(range(30), key=lambda index: -scores[index])
    assert reranked == [read[index] for index in order[:10]]


@pytest.mark.usefixtures("fake_model")
def test_rerank_setting_reads_each_pair_once_across_runs(
    tmp_path: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    question = "Can I swap a mug for one in a different colour?"
    cases = [case(question, ("returns-policy.md", "Exchanges"))]
    first, _ = search_lists(SETTINGS["rerank"], cases, passages, tmp_path)
    assert "reranked 30 pairs, 30 new, 0 saved before" in (
        capsys.readouterr().err
    )
    # A second measurement, as on a pull request's base and head: the
    # same pairs come from the saved scores, and the order is the same.
    second, _ = search_lists(SETTINGS["rerank"], cases, passages, tmp_path)
    assert "reranked 30 pairs, 0 new, 30 saved before" in (
        capsys.readouterr().err
    )
    assert len(fake_reranker.read) == 30
    assert second == first


@pytest.mark.usefixtures("fake_model")
def test_rerank_setting_scores_again_when_the_scores_version_changes(
    tmp_path: Path,
    fake_reranker: FakeReranker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    cases = [case("Can I swap a mug?", ("returns-policy.md", "Exchanges"))]
    search_lists(SETTINGS["rerank"], cases, passages, tmp_path)
    monkeypatch.setattr(rerank_module, "SCORES_VERSION", 2)
    search_lists(SETTINGS["rerank"], cases, passages, tmp_path)
    assert len(fake_reranker.read) == 60


def test_rerank_reads_only_pairs_it_has_no_saved_score_for() -> None:
    reranker = FakeReranker()
    found = [
        (1, passage("a.md", "Exchanges")),
        (2, passage("a.md", "Refunds")),
    ]
    saved: dict[str, float] = {}
    first = rerank_module.rerank(
        cast(CrossEncoder, reranker), "Swap a mug?", found, saved
    )
    assert len(saved) == 2
    # The same passages at other numbers: the key is the text, not the
    # number, so nothing is read again.
    moved = [(7, found[0][1]), (8, found[1][1])]
    again = rerank_module.rerank(
        cast(CrossEncoder, reranker), "Swap a mug?", moved, saved
    )
    assert len(reranker.read) == 2
    assert [score for _, score in again] == [score for _, score in first]
    # Another question is another pair.
    rerank_module.rerank(
        cast(CrossEncoder, reranker), "Refund a mug?", found, saved
    )
    assert len(reranker.read) == 4


def test_pair_key_keeps_the_question_and_the_text_apart() -> None:
    assert rerank_module.pair_key("ab", "c") != rerank_module.pair_key(
        "a", "bc"
    )


def test_rerank_setting_names_e5() -> None:
    assert SETTINGS["rerank"].model == embed.MODEL
    assert SETTINGS["rerank"].context


def test_hybrid_setting_names_e5() -> None:
    assert SETTINGS["hybrid"].model == embed.MODEL
    assert SETTINGS["hybrid"].context


def test_setting_defaults_to_docqa_size_without_a_line() -> None:
    setting = Setting("test", "a test", "children", "a-model")
    assert setting.size == CHILD_WORDS
    assert not setting.context


def reranked_by(
    question: str, numbers: list[int], passages: list[Passage]
) -> list[Passage]:
    """The first ten of numbers' passages, sorted by the fake reranker's
    scores for question, the search's order kept on a tie."""
    read = [passages[number - 1] for number in numbers]
    scores = FakeReranker().predict(
        [(question, f"{found.heading}\n{found.text}") for found in read]
    )
    order = sorted(range(len(read)), key=lambda index: -scores[index])
    return [read[index] for index in order[:10]]


@pytest.mark.usefixtures("fake_model")
def test_rewrite_setting_searches_the_rewrite_and_reranks_by_the_case(
    tmp_path: Path, fake_reranker: FakeReranker
) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    question = "Can it come on Saturday?"
    label = ("shipping.html", "Delivery times")
    [found], _ = search_lists(
        SETTINGS["rewrite"], [case(question, label)], passages, tmp_path
    )
    # E5 searched the text the model wrote ...
    [by_rewrite], _ = meaning_lists(
        SETTINGS["e5"],
        [case(f"{question} (rewritten)", label)],
        passages,
        tmp_path,
        30,
    )
    # ... and the reranker read the customer's own question with each of
    # the first 30.
    assert len(fake_reranker.read) == 30
    assert {asked for asked, _ in fake_reranker.read} == {question}
    assert found == reranked_by(question, by_rewrite, passages)


@pytest.mark.usefixtures("fake_model")
def test_multi_query_setting_merges_the_question_and_its_versions(
    tmp_path: Path, fake_reranker: FakeReranker
) -> None:
    documents = Path(__file__).parents[2] / "documents"
    passages = read_all(documents)
    question = "Can it come on Saturday?"
    label = ("shipping.html", "Delivery times")
    [found], _ = search_lists(
        SETTINGS["multi-query"], [case(question, label)], passages, tmp_path
    )
    asked = [question, f"{question} One?", f"{question} Two?"]
    lists = [
        meaning_lists(
            SETTINGS["e5"], [case(text, label)], passages, tmp_path, 30
        )[0][0]
        for text in asked
    ]
    merged = [number for number, _ in fuse(lists)][:30]
    assert found == reranked_by(question, merged, passages)


def test_hypothetical_setting_embeds_the_answer_as_a_passage(
    tmp_path: Path,
    fake_reranker: FakeReranker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    as_passages: list[str] = []
    as_questions: list[str] = []

    class SpyModel(FakeModel):
        def encode_document(self, texts: list[str]) -> list[list[Any]]:
            as_passages.extend(texts)
            return super().encode_document(texts)

        def encode_query(self, texts: list[str]) -> list[list[Any]]:
            as_questions.extend(texts)
            return super().encode_query(texts)

    monkeypatch.setattr(
        embed,
        "load_model",
        lambda name="": cast(SentenceTransformer, SpyModel()),
    )
    documents = Path(__file__).parents[2] / "documents"
    question = "Can it come on Saturday?"
    search_lists(
        SETTINGS["hypothetical"],
        [case(question, ("shipping.html", "Delivery times"))],
        read_all(documents),
        tmp_path,
    )
    assert f"An answer to: {question}" in as_passages
    assert as_questions == []
    assert {asked for asked, _ in fake_reranker.read} == {question}


def test_the_three_changes_are_settings_on_e5() -> None:
    for name in ("rewrite", "multi-query", "hypothetical"):
        assert SETTINGS[name].search == name
        assert SETTINGS[name].model == embed.MODEL
        assert SETTINGS[name].context
    # DocQA's own setting stays the reranker, last in the default list.
    assert DEFAULT[-1] == "rerank"
