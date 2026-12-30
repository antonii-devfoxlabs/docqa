"""Every open-weight model DocQA downloads: what it does, its licence and
its size. A model joins DocQA only with an entry here, and an entry needs
a licence someone has read. tests/test_models.py finds every model name
in DocQA's code and fails when one is missing from this list, or when its
licence is neither permissive nor reviewed."""

import random
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from docqa.compare import sign_test
from docqa.evaluate import CaseResult
from docqa.noise import DRAWS, SHARE

# Licences that let you use, change and ship a model for any purpose,
# paid products included, as long as you keep the licence and its notice
# with it. They are Hugging Face's licence tags, as a model card names
# them.
PERMISSIVE = frozenset({"apache-2.0", "mit"})

# Bytes each weight takes in the files the publishers ship: two, in the
# 16-bit formats bfloat16 and float16.
BYTES_PER_WEIGHT = 2


@dataclass(frozen=True)
class OpenModel:
    """One open-weight model. name is its name on Hugging Face; licence
    is the tag its card gives, empty when the card names none; parameters
    is the count of weights in its files, as Hugging Face reads them.
    copy_of names the model a converted copy was made from, whose licence
    it keeps. review says why a licence outside PERMISSIVE is fine for
    the way DocQA uses the model: someone read it and wrote it down."""

    name: str
    role: str
    licence: str
    parameters: int
    copy_of: str = ""
    review: str = ""


# Checked against each model's card on Hugging Face on 28 to 30 December
# 2026 (docqa models --hub checks again).
MODELS = (
    OpenModel(
        "Qwen/Qwen3-0.6B",
        "context lines, fine-tuning",
        "apache-2.0",
        751_632_384,
    ),
    OpenModel(
        "Qwen/Qwen3-1.7B",
        "answers (default), rewriting, routing",
        "apache-2.0",
        2_031_739_904,
    ),
    OpenModel(
        "Qwen/Qwen3-4B-Instruct-2507",
        "judge, SQL, links, answers",
        "apache-2.0",
        4_022_468_096,
    ),
    OpenModel(
        "microsoft/Phi-4-mini-instruct",
        "answers, judge",
        "mit",
        3_836_021_760,
    ),
    OpenModel(
        "ibm-granite/granite-4.2-3b",
        "answers, judge",
        "apache-2.0",
        3_659_737_600,
    ),
    OpenModel(
        "ibm-granite/granite-4.0-1b",
        "answers (measured in evals/models)",
        "apache-2.0",
        1_631_750_144,
    ),
    OpenModel(
        "ibm-granite/granite-4.0-350m",
        "fine-tuning (compared)",
        "apache-2.0",
        352_379_904,
    ),
    OpenModel(
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "fine-tuning (compared)",
        "apache-2.0",
        361_821_120,
    ),
    OpenModel(
        "allenai/OLMo-2-0425-1B-Instruct",
        "answers (measured in evals/models)",
        "apache-2.0",
        1_484_916_736,
    ),
    OpenModel(
        "intfloat/multilingual-e5-small",
        "embeddings (default)",
        "mit",
        117_654_272,
    ),
    OpenModel(
        "ibm-granite/granite-embedding-107m-multilingual",
        "embeddings, topic splits",
        "apache-2.0",
        106_994_304,
    ),
    OpenModel(
        "sentence-transformers/all-MiniLM-L6-v2",
        "embeddings (compared)",
        "apache-2.0",
        22_713_728,
    ),
    OpenModel(
        "Qwen/Qwen3-Embedding-0.6B",
        "embeddings (compared)",
        "apache-2.0",
        595_776_512,
    ),
    OpenModel(
        "BAAI/bge-reranker-v2-m3", "reranker", "apache-2.0", 567_755_777
    ),
    OpenModel(
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "small reranker, fine-tuning",
        "apache-2.0",
        22_714_113,
    ),
    OpenModel(
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "small reranker, fine-tuning",
        "apache-2.0",
        117_641_603,
    ),
    OpenModel(
        "cross-encoder/nli-deberta-v3-small",
        "passages that disagree",
        "apache-2.0",
        141_897_731,
    ),
    OpenModel(
        "Qwen/Qwen3-VL-2B-Instruct",
        "picture descriptions",
        "apache-2.0",
        2_127_532_032,
    ),
    OpenModel(
        "ibm-granite/granite-vision-3.3-2b",
        "picture descriptions (compared)",
        "apache-2.0",
        2_975_396_928,
    ),
    OpenModel(
        "google/siglip2-base-patch16-512",
        "picture search (default)",
        "apache-2.0",
        375_823_874,
    ),
    OpenModel(
        "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "picture search (compared)",
        "mit",
        151_277_439,
    ),
    OpenModel(
        "ModernVBERT/colmodernvbert-merged",
        "page search (default)",
        "mit",
        252_100_736,
    ),
    OpenModel(
        "vidore/colqwen2-v1.0-hf",
        "page search (compared)",
        "apache-2.0",
        2_209_182_336,
    ),
    OpenModel(
        "vidore/colpali-v1.3-hf",
        "page search (compared)",
        "gemma",
        2_924_613_488,
        review=(
            "Built on Google's PaliGemma, so it keeps the Gemma Terms of"
            " Use: any use, paid included, but never one the Gemma"
            " Prohibited Use Policy names, and whoever gets a copy from us"
            " must get those terms too. DocQA only measures it against"
            " the default in docqa pages and ships no copy."
        ),
    ),
    OpenModel(
        "onnx-community/Qwen3-0.6B-ONNX",
        "suggested questions on the web page",
        "",
        751_632_384,
        copy_of="Qwen/Qwen3-0.6B",
    ),
    OpenModel(
        "ggml-org/Qwen3-1.7B-GGUF",
        "answers, GGUF (measured)",
        "apache-2.0",
        2_031_739_904,
        copy_of="Qwen/Qwen3-1.7B",
    ),
    OpenModel(
        "ibm-granite/granite-4.0-1b-GGUF",
        "answers, GGUF (measured)",
        "apache-2.0",
        1_631_750_144,
        copy_of="ibm-granite/granite-4.0-1b",
    ),
    OpenModel(
        "allenai/OLMo-2-0425-1B-Instruct-GGUF",
        "answers, GGUF (measured)",
        "",
        1_484_916_736,
        copy_of="allenai/OLMo-2-0425-1B-Instruct",
    ),
    OpenModel(
        "Qwen/Qwen3-8B-GGUF",
        "teacher (docqa write, docqa mark)",
        "apache-2.0",
        8_190_735_360,
    ),
    OpenModel(
        "ibm-granite/granite-4.2-8b-GGUF",
        "teacher (compared)",
        "apache-2.0",
        8_791_592_960,
    ),
    OpenModel(
        "mistralai/Ministral-3-8B-Instruct-2512-GGUF",
        "teacher (compared)",
        "apache-2.0",
        8_489_553_920,
    ),
)


def original(name: str) -> str:
    """The model a converted copy was made from, or the name itself."""
    copies = {model.name: model.copy_of for model in MODELS if model.copy_of}
    return copies.get(name, name)


# A model's name on Hugging Face, in quotes: an owner and a name with a
# slash between. Media types, such as "application/json", have the same
# shape and are left out by their first part.
NAME = re.compile(r"""["']([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)["']""")
MEDIA_TYPES = frozenset(
    {"application", "audio", "font", "image", "multipart", "text", "video"}
)


def named_models(texts: Iterable[str]) -> set[str]:
    """Every model name in quotes in the texts: Python or TypeScript code."""
    found = set()
    for text in texts:
        for name in NAME.findall(text):
            if name.split("/")[0] not in MEDIA_TYPES:
                found.add(name)
    return found


def licence_of(model: OpenModel, models: Iterable[OpenModel]) -> str:
    """The licence a model is used under: its own, or for a converted copy
    whose card names none, the licence of the model it was made from."""
    if model.licence or not model.copy_of:
        return model.licence
    for original in models:
        if original.name == model.copy_of:
            return original.licence
    return ""


def licence_problems(models: Iterable[OpenModel]) -> list[str]:
    """What stops a model from joining DocQA: no licence at all, or one
    outside PERMISSIVE that nobody has reviewed."""
    listed = list(models)
    problems = []
    for model in listed:
        licence = licence_of(model, listed)
        if not licence:
            problems.append(f"{model.name}: its card names no licence")
        elif licence not in PERMISSIVE and not model.review:
            problems.append(
                f"{model.name}: {licence} is not permissive; review it"
            )
    return problems


def gigabytes(parameters: int) -> float:
    """How many gigabytes the weights take in 16-bit files."""
    return parameters * BYTES_PER_WEIGHT / 1e9


def hub_facts(name: str) -> tuple[str, int]:
    """The licence and the count of weights Hugging Face gives for a model
    today: a network call, but no key for a public model."""
    # Imported here, so the tests and the table never load it.
    from huggingface_hub import HfApi

    info = HfApi().model_info(name)
    card = info.card_data
    licence = str(card.get("license") or "") if card else ""
    parameters = info.safetensors.total if info.safetensors else 0
    return licence, parameters


def hub_differences(
    models: Iterable[OpenModel],
    facts: Callable[[str], tuple[str, int]] = hub_facts,
) -> list[str]:
    """Where this list and Hugging Face disagree: a licence changed, or the
    files hold another count of weights. A copy whose files Hugging Face
    cannot count is not compared on size."""
    differences = []
    for model in models:
        licence, parameters = facts(model.name)
        if licence != model.licence:
            differences.append(
                f"{model.name}: licence {licence or 'none'} on Hugging "
                f"Face, {model.licence or 'none'} here"
            )
        if parameters and parameters != model.parameters:
            differences.append(
                f"{model.name}: {parameters:,} parameters on Hugging Face, "
                f"{model.parameters:,} here"
            )
    return differences


@dataclass(frozen=True)
class ModelChange:
    """How a second model did against a first on the same cases, for one
    measure: how many each got right, how many cases the second fixed and
    broke, the sign test's chance, and the 95% interval of the change in
    the share right."""

    first: int
    second: int
    fixed: int
    broken: int
    chance: float
    low: float
    high: float


def model_change(
    first: list[CaseResult],
    second: list[CaseResult],
    measure: str,
    draws: int = DRAWS,
    seed: int = 1,
) -> ModelChange:
    """Compare two saved runs of docqa eval case by case, on given or
    whole. The interval comes from a paired bootstrap, as in docqa runs:
    each draw takes cases with replacement and keeps a case's two results
    together, so both models are always read on the same questions."""
    second_by_question = {result.question: result for result in second}
    if len(first) != len(second) or set(second_by_question) != {
        result.question for result in first
    }:
        raise ValueError("the two runs did not ask the same questions")
    pairs = [
        (
            int(getattr(result, measure)),
            int(getattr(second_by_question[result.question], measure)),
        )
        for result in first
    ]
    fixed = sum(1 for before, after in pairs if after > before)
    broken = sum(1 for before, after in pairs if after < before)
    picker = random.Random(seed)
    changes = []
    for _ in range(draws):
        drawn = picker.choices(pairs, k=len(pairs))
        changes.append(
            sum(after - before for before, after in drawn) / len(drawn)
        )
    changes.sort()
    left_out = round(draws * (1 - SHARE) / 2)
    return ModelChange(
        first=sum(before for before, _ in pairs),
        second=sum(after for _, after in pairs),
        fixed=fixed,
        broken=broken,
        chance=sign_test(fixed, broken),
        low=changes[left_out],
        high=changes[draws - 1 - left_out],
    )
