"""Pictures found by a question in words: the help centre's screenshots and
drawings, searched two ways. In one shared space, where a model with an
image half and a text half puts a picture and a sentence about it close
together. Or by descriptions: a vision-language model writes a description of
each picture, and DocQA's own embedding model searches the descriptions as
it searches passages."""

import base64
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from docqa.ingest import access_of, read_access
from docqa.search import fuse
from docqa.similarity import dot, normalize

if TYPE_CHECKING:
    from anthropic import Anthropic
    from google import genai
    from openai import OpenAI
    from PIL.Image import Image

# The kinds of file a picture may be, and the media type each is sent as.
FORMATS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

# The shared space: LAION's open CLIP, trained by LAION on two billion
# picture and caption pairs (MIT licence), and Google's SigLIP 2 (Apache
# 2.0). Both have an image half and a text half that put a picture and a
# caption of it close together. SigLIP 2 at 512 pixels found the most on
# DocQA's pictures (MRR 0.72, against CLIP's 0.59) and is the default.
CLIP = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
SIGLIP = "google/siglip2-base-patch16-512"
SPACE_MODEL = SIGLIP
# SigLIP was trained on questions padded to 64 tokens. Padded only to the
# longest question, as sentence-transformers does by default, its text
# vectors land far from the pictures: on DocQA's cases MRR fell from 0.68
# to 0.25. CLIP needs no such padding.
SIGLIP_TEXT = {
    "text": {"padding": "max_length", "max_length": 64, "truncation": True}
}

# The describer, a vision-language model that reads a picture and writes
# about it: Qwen3-VL 2B Instruct (Apache 2.0). Of the three measured on
# DocQA's pictures, it found the most by the words printed on them, about
# level with Granite Vision 3.3 over every case (MRR 0.72 and 0.71), and
# described them fastest.
DESCRIBER = "Qwen/Qwen3-VL-2B-Instruct"
# Granite Vision gives garbled text in four-byte numbers on the chip's
# graphics part and runs out of memory there; two bytes a weight is fine.
# Qwen3-VL gives garbled text in two bytes a weight, so it keeps four.
HALF_SIZE = ("ibm-granite/granite-vision-3.3-2b",)
# Asked of every picture. The describer says what kind of picture it is
# and what it shows, then copies the words printed on it: a screenshot's
# words are what a customer types when they ask about it.
INSTRUCTION = (
    "This picture is from a shop's help centre. In one or two sentences,"
    " say what kind of picture it is, a screenshot of a page or a drawing,"
    " and what it shows. Then write Words: and copy the words printed on"
    " it, or write none."
)
DESCRIPTION_TOKENS = 160
# A hosted model may think before it writes, and its thinking counts
# toward the limit.
HOSTED_TOKENS = 1000
# Raised whenever a change to the code changes the descriptions or the
# vectors made of a picture, so every picture is read again.
VERSION = 1
# How many pictures a search shows.
TOP = 3


@dataclass(frozen=True)
class Picture:
    """One picture: its file's name, who may read it and the SHA-256 of
    its bytes, under which its description and vectors are saved."""

    name: str
    access: str
    fingerprint: str


@dataclass(frozen=True)
class Found:
    """A picture a search found, and how close it came to the question:
    the cosine similarity, 1 when they point the same way."""

    picture: Picture
    score: float


def read_pictures(folder: Path) -> list[Picture]:
    """The pictures in the folder, in name order, each with its access
    from the folder's access.toml: a picture it does not list is for
    staff only, as a document is."""
    public = read_access(folder)
    pictures = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in FORMATS:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            pictures.append(
                Picture(path.name, access_of(path.name, public), digest)
            )
    return pictures


def model_file(folder: Path, kind: str, model_name: str) -> Path:
    """Where the descriptions or vectors one model made are saved, beside
    the store: .docqa/pictures/<kind>/<model>.json."""
    safe = model_name.replace("/", "--")
    return folder / ".docqa" / "pictures" / kind / f"{safe}.json"


def load_saved(path: Path, made_by: dict[str, Any]) -> dict[str, Any]:
    """What a file of saved results holds, by fingerprint; nothing when
    the file is missing or was made another way."""
    if not path.is_file():
        return {}
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored["made_by"] != made_by:
        return {}
    saved: dict[str, Any] = stored["saved"]
    return saved


def save(path: Path, made_by: dict[str, Any], saved: dict[str, Any]) -> None:
    """Save the results beside the store, whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    text = json.dumps({"made_by": made_by, "saved": saved}, indent=1)
    partial.write_text(text + "\n", encoding="utf-8")
    partial.replace(path)


def open_picture(path: Path) -> Image:
    """The picture as red, green and blue pixels, as every model here
    reads it."""
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


# Pictures in, one vector each, out; and the same for questions.
Embedder = Callable[[list[Path]], list[list[float]]]
QuestionEmbedder = Callable[[str], list[float]]


def space_model(model_name: str) -> tuple[Embedder, QuestionEmbedder]:
    """A shared-space model's two halves: one turns pictures into vectors,
    the other a question, both set to length 1."""
    # Imported here, so a search of the descriptions never loads the image
    # model.
    from sentence_transformers import SentenceTransformer

    # transformers 5.27 checks SigLIP's token ids against a default
    # vocabulary of 32,000 before it reads the model's own, of 256,000, and
    # warns about ids that are fine. Only that one warning is dropped.
    logging.getLogger("transformers.configuration_utils").addFilter(
        lambda record: "within the vocabulary" not in record.getMessage()
    )
    model = SentenceTransformer(model_name)

    def pictures(paths: list[Path]) -> list[list[float]]:
        images = [open_picture(path) for path in paths]
        vectors = model.encode(images)
        return [
            normalize([float(value) for value in vector])
            for vector in vectors
        ]

    text_options = SIGLIP_TEXT if "siglip" in model_name.lower() else {}

    def question(text: str) -> list[float]:
        vector = model.encode([text], processing_kwargs=text_options)[0]
        return normalize([float(value) for value in vector])

    return pictures, question


def space_vectors(
    folder: Path,
    pictures: list[Picture],
    model_name: str,
    embed_pictures: Embedder,
) -> dict[str, list[float]]:
    """Each picture's vector in the shared space, by its name. Vectors
    are saved under the picture's fingerprint, so only a new or changed
    picture is embedded again."""
    path = model_file(folder, "vectors", model_name)
    made_by = {"version": VERSION, "model": model_name}
    saved = load_saved(path, made_by)
    missing = [
        picture for picture in pictures if picture.fingerprint not in saved
    ]
    if missing:
        vectors = embed_pictures(
            [folder / picture.name for picture in missing]
        )
        for picture, vector in zip(missing, vectors, strict=True):
            saved[picture.fingerprint] = vector
        kept = {picture.fingerprint for picture in pictures}
        save(
            path,
            made_by,
            {
                fingerprint: value
                for fingerprint, value in saved.items()
                if fingerprint in kept
            },
        )
    return {picture.name: saved[picture.fingerprint] for picture in pictures}


# A picture's path in, its description out.
Describer = Callable[[Path], str]


# What a vision-language model is shown, in order: text, or a picture's
# path.
Content = list[str | Path]
# The content and the most tokens the reply may take, in; the reply, out.
VisionModel = Callable[[Content, int], str]


def vision_model(name: str = DESCRIBER) -> VisionModel:
    """An open-weight vision-language model on this computer: on a Mac's
    graphics chip (Metal, which PyTorch calls mps), and on the processor
    elsewhere, as DocQA's PyTorch on Linux and Windows is the CPU build.
    It reads the content, pictures and text in their order, as one user
    turn. Greedy decoding: on one computer, the same content always gets
    the same reply."""
    # Imported here, so the tests, which load no model, never import them.
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.bfloat16 if name in HALF_SIZE else torch.float32
    processor = AutoProcessor.from_pretrained(name)  # type: ignore[no-untyped-call]
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)

    def write(content: Content, tokens: int) -> str:
        parts = [
            {"type": "image", "image": open_picture(part)}
            if isinstance(part, Path)
            else {"type": "text", "text": part}
            for part in content
        ]
        messages = [{"role": "user", "content": parts}]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=tokens, do_sample=False
            )
        written = output[0][inputs["input_ids"].shape[1] :]
        text: str = processor.decode(
            written,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return text.strip()

    return write


def local_describer(
    name: str = DESCRIBER,
    instruction: str = INSTRUCTION,
    tokens: int = DESCRIPTION_TOKENS,
) -> Describer:
    """An open-weight describer on this computer (vision_model): the
    picture, then the instruction, answered in at most tokens tokens."""
    write = vision_model(name)
    return lambda path: write([path, instruction], tokens)


def picture_data(path: Path) -> tuple[str, str]:
    """The picture's media type and its bytes as base64 text, as every
    provider's API takes a picture inside the request."""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return FORMATS[path.suffix.lower()], data


def describe_anthropic(
    client: Anthropic, model: str, instruction: str = INSTRUCTION
) -> Describer:
    """Claude through Anthropic's SDK: the picture first, then the
    instruction, the order its vision guide recommends."""
    from anthropic.types import (
        Base64ImageSourceParam,
        ImageBlockParam,
        MessageParam,
        TextBlockParam,
    )

    def describe(path: Path) -> str:
        media_type, data = picture_data(path)
        source: Base64ImageSourceParam = {
            "type": "base64",
            "media_type": media_type,  # type: ignore[typeddict-item]
            "data": data,
        }
        image: ImageBlockParam = {"type": "image", "source": source}
        text: TextBlockParam = {"type": "text", "text": instruction}
        message: MessageParam = {"role": "user", "content": [image, text]}
        reply = client.messages.create(
            model=model, max_tokens=HOSTED_TOKENS, messages=[message]
        )
        return "".join(
            block.text for block in reply.content if block.type == "text"
        ).strip()

    return describe


def describe_google(
    client: genai.Client, model: str, instruction: str = INSTRUCTION
) -> Describer:
    """Gemini through Google's SDK, the Interactions API: the instruction,
    then the picture, the order Google's guide gives for one picture."""
    from google.genai.interactions import Interaction

    def describe(path: Path) -> str:
        media_type, data = picture_data(path)
        interaction = client.interactions.create(
            model=model,
            input=[
                {"type": "text", "text": instruction},
                {"type": "image", "data": data, "mime_type": media_type},
            ],
            generation_config={"max_output_tokens": HOSTED_TOKENS},
            store=False,
            stream=False,
        )
        assert isinstance(interaction, Interaction)
        return (interaction.output_text or "").strip()

    return describe


def describe_openai(
    client: OpenAI, model: str, instruction: str = INSTRUCTION
) -> Describer:
    """GPT through OpenAI's SDK, the Responses API: the instruction and
    the picture as a data URL in one user message."""

    def describe(path: Path) -> str:
        media_type, data = picture_data(path)
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": instruction},
                        {
                            "type": "input_image",
                            "image_url": f"data:{media_type};base64,{data}",
                            "detail": "auto",
                        },
                    ],
                }
            ],
            max_output_tokens=HOSTED_TOKENS,
            store=False,
        )
        return response.output_text.strip()

    return describe


def descriptions(
    folder: Path,
    pictures: list[Picture],
    describer_name: str,
    describe: Describer,
    keep: bool = True,
    instruction: str = INSTRUCTION,
    tokens: int = DESCRIPTION_TOKENS,
) -> dict[str, str]:
    """Each picture's description, by its name. With keep, descriptions
    are saved under the picture's fingerprint, so a picture is described
    once; a hosted describer's are not kept, as its replies elsewhere in
    DocQA are not. instruction and tokens say what describe was asked,
    so a description asked another way is made again."""
    path = model_file(folder, "descriptions", describer_name)
    made_by = {
        "version": VERSION,
        "describer": describer_name,
        "instruction": instruction,
        "tokens": tokens,
    }
    saved = load_saved(path, made_by) if keep else {}
    missing = [
        picture for picture in pictures if picture.fingerprint not in saved
    ]
    for picture in missing:
        saved[picture.fingerprint] = describe(folder / picture.name)
    if missing and keep:
        kept = {picture.fingerprint for picture in pictures}
        save(
            path,
            made_by,
            {
                fingerprint: value
                for fingerprint, value in saved.items()
                if fingerprint in kept
            },
        )
    return {picture.name: saved[picture.fingerprint] for picture in pictures}


def rank(
    question: list[float],
    vectors: dict[str, list[float]],
    pictures: list[Picture],
    groups: list[str],
) -> list[Found]:
    """The pictures the reader's groups may read, closest to the question
    first. The access filter comes before the ranking, as in every DocQA
    search, so a picture the reader may not see takes no place."""
    allowed = [picture for picture in pictures if picture.access in groups]
    found = [
        Found(picture, dot(question, vectors[picture.name]))
        for picture in allowed
    ]
    return sorted(found, key=lambda item: item.score, reverse=True)


def fuse_found(rankings: list[list[Found]]) -> list[Found]:
    """Merge the rankings of several ways into one by reciprocal rank
    fusion, as DocQA merges E5 and BM25: by place, never by score, since
    each way's cosines are on a scale of their own. Each picture's score
    is its fused score."""
    pictures = {item.picture.name: item.picture for item in rankings[0]}
    names = sorted(pictures)
    numbers = {name: number for number, name in enumerate(names)}
    fused = fuse(
        [[numbers[item.picture.name] for item in found] for found in rankings]
    )
    return [Found(pictures[names[number]], score) for number, score in fused]


@dataclass(frozen=True)
class PictureCase:
    """One question, the kind of question it is, who asks it and the
    pictures that answer it. kind is "words" when the question uses words
    printed on the picture, "look" when it only says what the picture
    shows."""

    question: str
    kind: str
    reader: str
    pictures: list[str]


def load_picture_cases(path: Path) -> list[PictureCase]:
    """The cases of a file of picture questions."""
    items = json.loads(path.read_text(encoding="utf-8"))
    return [
        PictureCase(
            item["question"],
            item["kind"],
            item.get("reader", "customer"),
            item["pictures"],
        )
        for item in items
    ]


def first_place(case: PictureCase, found: list[Found]) -> int:
    """The place of the first picture that answers the case, counted from
    1; 0 when the search did not return one."""
    for place, item in enumerate(found, start=1):
        if item.picture.name in case.pictures:
            return place
    return 0


@dataclass(frozen=True)
class PictureScores:
    """How often the right picture came first and in the first three, of
    the cases, and the mean reciprocal rank."""

    cases: int
    first: int
    top_three: int
    mrr: float


def picture_scores(places: list[int]) -> PictureScores:
    """The scores of a list of first places, one per case."""
    return PictureScores(
        cases=len(places),
        first=sum(place == 1 for place in places),
        top_three=sum(1 <= place <= TOP for place in places),
        mrr=sum(1 / place for place in places if place) / len(places)
        if places
        else 0.0,
    )
