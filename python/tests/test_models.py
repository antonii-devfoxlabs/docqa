from pathlib import Path

from docqa.compare import sign_test
from docqa.evaluate import (
    CaseResult,
    load_cases,
    load_results,
    load_weights,
    save_results,
)
from docqa.models import (
    MODELS,
    OpenModel,
    gigabytes,
    hub_differences,
    licence_of,
    licence_problems,
    model_change,
    named_models,
    original,
)

ROOT = Path(__file__).parents[2]


def code_texts() -> list[str]:
    """DocQA's Python code and the web page's TypeScript, tests and the
    list itself left out: a test may name a model that DocQA never
    downloads, and models.py names every model it lists."""
    files = [
        path
        for path in sorted((ROOT / "python" / "src").rglob("*.py"))
        if path.name != "models.py"
    ]
    for folder in ("lib", "app"):
        files += sorted((ROOT / "web" / folder).rglob("*.ts"))
        files += sorted((ROOT / "web" / folder).rglob("*.tsx"))
    return [path.read_text(encoding="utf-8") for path in files]


def saved_run_models() -> set[str]:
    """The models whose eval runs DocQA keeps in evals/models/."""
    runs = (ROOT / "evals" / "models").glob("*.json")
    return {load_results(path)[0] for path in runs}


def test_every_model_named_in_the_code_is_listed() -> None:
    listed = {model.name for model in MODELS}
    missing = named_models(code_texts()) - listed
    assert missing == set(), "add these to MODELS in models.py"


def test_every_listed_model_is_still_used() -> None:
    used = named_models(code_texts()) | saved_run_models()
    stale = {model.name for model in MODELS} - used
    assert stale == set(), "DocQA no longer uses these; take them out"


def test_every_licence_is_permissive_or_reviewed() -> None:
    assert licence_problems(MODELS) == []


def test_a_licence_outside_the_permissive_ones_needs_a_review() -> None:
    llama = OpenModel("meta-llama/Example", "answers", "llama3.2", 10)
    reviewed = OpenModel(
        "meta-llama/Other", "answers", "llama3.2", 10, review="read it"
    )
    assert licence_problems([llama, reviewed]) == [
        "meta-llama/Example: llama3.2 is not permissive; review it"
    ]


def test_a_card_with_no_licence_stops_the_model() -> None:
    unknown = OpenModel("someone/model", "answers", "", 10)
    assert licence_problems([unknown]) == [
        "someone/model: its card names no licence"
    ]


def test_a_copy_keeps_the_licence_of_the_model_it_was_made_from() -> None:
    original = OpenModel("owner/model", "answers", "mit", 10)
    copy = OpenModel("other/model-ONNX", "answers", "", 10, "owner/model")
    assert licence_of(copy, [original, copy]) == "mit"
    assert licence_problems([original, copy]) == []
    assert licence_problems([copy]) == [
        "other/model-ONNX: its card names no licence"
    ]


def test_names_in_quotes_are_found_and_media_types_are_not() -> None:
    text = (
        'MODEL = "Qwen/Qwen3-1.7B"\n'
        "headers = {'Content-Type': 'application/json'}\n"
        'local: "onnx-community/Qwen3-0.6B-ONNX",\n'
        'kind = "text/event-stream"\n'
    )
    assert named_models([text]) == {
        "Qwen/Qwen3-1.7B",
        "onnx-community/Qwen3-0.6B-ONNX",
    }


def test_sixteen_bit_files_take_two_bytes_a_weight() -> None:
    assert round(gigabytes(2_031_739_904), 2) == 4.06


def test_hub_differences_name_a_changed_licence_and_size() -> None:
    models = [
        OpenModel("owner/same", "answers", "mit", 10),
        OpenModel("owner/changed", "answers", "apache-2.0", 10),
        OpenModel("owner/copy", "answers", "", 10, "owner/same"),
    ]
    facts = {
        "owner/same": ("mit", 10),
        "owner/changed": ("other", 12),
        "owner/copy": ("", 0),
    }
    assert hub_differences(models, facts.__getitem__) == [
        "owner/changed: licence other on Hugging Face, apache-2.0 here",
        "owner/changed: 12 parameters on Hugging Face, 10 here",
    ]


def test_saved_results_come_back_as_they_were(tmp_path: Path) -> None:
    results = [CaseResult("Who wrote it?", True, False, True)]
    save_results(tmp_path / "run.json", "Qwen/Qwen3-1.7B", results)
    assert load_results(tmp_path / "run.json") == ("Qwen/Qwen3-1.7B", results)
    assert load_weights(tmp_path / "run.json") == "16 bits"
    save_results(
        tmp_path / "small.json",
        "Qwen/Qwen3-1.7B",
        results,
        "8 bits, groups of 128",
    )
    assert load_weights(tmp_path / "small.json") == "8 bits, groups of 128"


def test_model_change_counts_fixed_and_broken_cases() -> None:
    first = [
        CaseResult(f"q{number}", True, given, True)
        for number, given in enumerate([True] * 6 + [False] * 4)
    ]
    second = [
        CaseResult(f"q{number}", True, given, True)
        for number, given in enumerate([False] + [True] * 9)
    ]
    change = model_change(first, second, "given")
    assert (change.first, change.second) == (6, 9)
    assert (change.fixed, change.broken) == (4, 1)
    assert change.low <= 0.3 <= change.high
    assert round(change.chance, 3) == round(sign_test(4, 1), 3)


def test_model_change_with_nothing_moved_has_a_zero_interval() -> None:
    same = [CaseResult(f"q{number}", True, True, True) for number in range(5)]
    change = model_change(same, same, "whole")
    assert (change.fixed, change.broken, change.low, change.high) == (
        0,
        0,
        0.0,
        0.0,
    )


def test_every_saved_run_asked_the_questions_of_the_eval_set() -> None:
    evals = ROOT / "evals"
    asked = sorted(
        case.question for case in load_cases(evals / "questions.json")
    )
    runs = sorted((evals / "models").glob("*.json"))
    assert runs, "evals/models/ keeps the measured runs"
    for path in runs:
        model, results = load_results(path)
        assert model in {entry.name for entry in MODELS}, path.name
        assert sorted(result.question for result in results) == asked, (
            f"{path.name} was measured on other questions; measure it again"
        )


def test_a_copy_answers_for_the_model_it_was_made_from() -> None:
    assert original("ggml-org/Qwen3-1.7B-GGUF") == "Qwen/Qwen3-1.7B"
    assert original("Qwen/Qwen3-1.7B") == "Qwen/Qwen3-1.7B"
    assert original("qwen3:1.7b") == "qwen3:1.7b"
