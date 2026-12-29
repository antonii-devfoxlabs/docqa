from docqa.baseline import by_rule, learn_vectors, learn_words, top_words
from docqa.examples import Example
from docqa.where import BOTH, TABLES, TEXT


def examples_of(place: str, questions: list[str]) -> list[Example]:
    return [
        Example(question, place, question, "hand") for question in questions
    ]


EXAMPLES = [
    *examples_of(
        TABLES,
        [
            "What was the average total in June?",
            "Which country has the highest total?",
            "What is the average refund?",
            "Total orders in July?",
        ],
    ),
    *examples_of(
        TEXT,
        [
            "Can I return a mug?",
            "How do I clean a shade?",
            "Do I pay the postage?",
            "Can I pay with a gift card?",
        ],
    ),
]


def test_the_rule_reads_how_many_and_how_much_anywhere() -> None:
    assert by_rule("How many mugs were sold?") == TABLES
    assert by_rule("In June, how much did we refund?") == TABLES
    assert by_rule("How long does a refund take?") == TEXT
    # What the rule cannot know: this answer is in the text.
    assert by_rule("How much does a mug cost?") == TABLES


def test_words_learns_which_words_go_with_a_place() -> None:
    model = learn_words(EXAMPLES)
    given = model.predict(
        ["What was the average order in May?", "Can I wash a mug?"]
    )
    assert list(given) == [TABLES, TEXT]


def test_top_words_names_the_words_that_pull_to_each_place() -> None:
    three = EXAMPLES + examples_of(
        BOTH, ["How many mugs came back, and who pays?"]
    )
    found = top_words(learn_words(three), 3)
    assert set(found) == {TABLES, TEXT, BOTH}
    assert "i" in found[TEXT]
    assert "and" in found[BOTH]


def test_vectors_learns_from_the_vectors_alone() -> None:
    vectors = {
        example.question: [1.0, 0.0]
        if example.place == TABLES
        else [0.0, 1.0]
        for example in EXAMPLES
    }
    model = learn_vectors(EXAMPLES, vectors)
    assert list(model.predict([[0.9, 0.1], [0.1, 0.9]])) == [TABLES, TEXT]


def test_balance_makes_a_rare_place_count() -> None:
    # Nine questions of the text and one of both, all with one vector: an
    # even count follows the nine, a balanced one gives both the same pull.
    many = examples_of(TEXT, [f"Question {number}?" for number in range(9)])
    rare = examples_of(BOTH, ["And this one?"])
    vectors = {item.question: [1.0] for item in many + rare}
    even = learn_vectors(many + rare, vectors, balanced=False)
    balanced = learn_vectors(many + rare, vectors)
    [even_odds] = even.predict_proba([[1.0]])
    [balanced_odds] = balanced.predict_proba([[1.0]])
    at = list(even.classes_).index(BOTH)
    assert even_odds[at] < 0.2
    assert 0.45 < balanced_odds[at] < 0.55
