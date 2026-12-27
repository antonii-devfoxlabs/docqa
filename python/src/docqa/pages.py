"""Pages of PDF files found by a question in words. Every page is drawn as a
picture, so a page can be searched by what it shows as well as by its text
layer: a slide whose numbers sit in a chart, a scanned letter, a scan whose
hidden text is wrong. Four ways: the page's text, read as Module 2 reads
it; a description a vision-language model writes of the page's picture;
one vector of the picture in a shared space; and one small vector for each
patch of the picture, matched word by word against the question (late
interaction)."""

import hashlib
import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
import pdfplumber
from numpy.typing import NDArray
from pdfplumber.page import Page as PdfPage

from docqa.ingest import access_of, read_access
from docqa.pdf import is_scan, ocr_lines, page_lines, reading_order, text_of
from docqa.pictures import Found, Picture, load_saved, save
from docqa.search import fuse

# How sharply a page is drawn, in dots per inch. 100 keeps a slide's
# smallest words readable to every model here; each model shrinks or cuts
# the picture to its own size anyway.
RESOLUTION = 100

# The models that keep one small vector for each patch of a page and each
# word of a question. ColModernVBERT (MIT licence) has 250 million
# parameters and is the default: on DocQA's pages it found more than
# ColPali and ColQwen2, which are about ten times larger, in half the
# time.
COLMODERNVBERT = "ModernVBERT/colmodernvbert-merged"
COLPALI = "vidore/colpali-v1.3-hf"
COLQWEN = "vidore/colqwen2-v1.0-hf"
PATCH_MODEL = COLMODERNVBERT
# ColPali and ColQwen2 have about 3 and 2 billion parameters: in two bytes
# a weight they fit in a laptop's memory.
HALF_SIZE = (COLPALI, COLQWEN)

# Asked of every page when a describer writes about it. A page holds more
# than a picture: its numbers and its words are what people ask about.
PAGE_INSTRUCTION = (
    "This is one page of a PDF from a shop: a slide, a letter, a form or a"
    " leaflet. In two or three sentences, say what kind of page it is and"
    " what it shows, with the numbers in its charts or tables. Then write"
    " Words: and copy the words printed on it."
)
PAGE_TOKENS = 320

# Raised whenever a change to the code changes how a page is drawn or read,
# so every page is drawn and read again.
VERSION = 1


@dataclass(frozen=True)
class Page:
    """One page of a PDF: the file's name, the page's number from 1, who
    may read it, what Module 2's parser reads of it, and its picture,
    drawn into the images folder."""

    document: str
    number: int
    access: str
    text: str
    image: Picture

    @property
    def label(self) -> str:
        """How DocQA names the page: "trading-review.pdf p. 4"."""
        return f"{self.document} p. {self.number}"


def images_folder(folder: Path) -> Path:
    """Where the pages' pictures are drawn, beside the store."""
    return folder / ".docqa" / "page-images"


def layer_text(page: PdfPage) -> str:
    """What Module 2's parser reads of one page: its text layer in reading
    order, with a [Picture: ...] line for the words OCR finds in each of
    its pictures. A scan is read by OCR, and gives nothing when Tesseract
    is not installed. A page whose text layer is wrong gives the wrong
    text: the parser trusts the layer."""
    if is_scan(page):
        lines = ocr_lines(page) if shutil.which("tesseract") else []
    else:
        lines = reading_order(page_lines(page), page.width / 2)
    return "\n".join(text_of(line) for line in lines)


def read_pages(folder: Path) -> list[Page]:
    """Every page of every PDF in the folder, in name order, each with its
    access from the folder's access.toml. A page is drawn and read once:
    the results are saved under the SHA-256 of the PDF's bytes, so only a
    new or changed PDF is drawn and read again."""
    public = read_access(folder)
    images = images_folder(folder)
    index = images / "pages.json"
    made_by = {
        "version": VERSION,
        "resolution": RESOLUTION,
        "ocr": shutil.which("tesseract") is not None,
    }
    saved = load_saved(index, made_by)
    pages: list[Page] = []
    changed = False
    kept = set()
    for path in sorted(folder.glob("*.pdf")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        kept.add(digest)
        if digest not in saved:
            saved[digest] = draw_pages(path, images)
            changed = True
        for number, item in enumerate(saved[digest], start=1):
            image = images / item["image"]
            picture = Picture(
                image.name,
                access_of(path.name, public),
                hashlib.sha256(image.read_bytes()).hexdigest(),
            )
            pages.append(
                Page(
                    path.name,
                    number,
                    picture.access,
                    item["text"],
                    picture,
                )
            )
    if changed:
        save(
            index,
            made_by,
            {
                digest: item
                for digest, item in saved.items()
                if digest in kept
            },
        )
    return pages


def draw_pages(path: Path, images: Path) -> list[dict[str, str]]:
    """Draw each page of the PDF as a PNG picture in the images folder and
    read its text; one entry per page, with the picture's file name."""
    images.mkdir(parents=True, exist_ok=True)
    drawn = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            name = f"{path.stem}-p{number:02d}.png"
            picture = page.to_image(resolution=RESOLUTION).original
            picture.convert("RGB").save(images / name, format="PNG")
            drawn.append({"image": name, "text": layer_text(page)})
    return drawn


# Pictures in, one matrix each out: a row of 128 numbers for each patch.
PatchEmbedder = Callable[[list[Path]], list[NDArray[numpy.float32]]]
# A question in, a matrix out: a row for each of its tokens.
QuestionPatches = Callable[[str], NDArray[numpy.float32]]


def quiet_loading() -> None:
    """Drop three warnings that transformers 5.27 prints while it loads
    these models, about weights and settings that are fine. ColModernVBERT's
    file keeps a second copy of its last layer, which sentence-transformers
    loads from its own folder; ColQwen2's settings use the older name of
    one setting."""
    noise = ("custom_text_proj", "rope_scaling", "mrope_section")
    for name in (
        "transformers.modeling_utils",
        "transformers.configuration_utils",
        "transformers.modeling_rope_utils",
    ):
        logging.getLogger(name).addFilter(
            lambda record: (
                not any(word in record.getMessage() for word in noise)
            )
        )


def patch_model(model_name: str) -> tuple[PatchEmbedder, QuestionPatches]:
    """A late-interaction model's two sides: one turns each page's picture
    into a vector for each patch, the other turns a question into a vector
    for each token. Every vector has length 1."""
    # Imported here, so a search that needs no picture never loads them.
    import torch
    from sentence_transformers import MultiVectorEncoder

    quiet_loading()
    dtype = torch.bfloat16 if model_name in HALF_SIZE else torch.float32
    model = MultiVectorEncoder(model_name, model_kwargs={"dtype": dtype})

    def pictures(paths: list[Path]) -> list[NDArray[numpy.float32]]:
        from docqa.pictures import open_picture

        images = [open_picture(path) for path in paths]
        matrices = model.encode_document(images, batch_size=2)
        return [
            matrix.float().cpu().numpy().astype(numpy.float32)
            for matrix in matrices
        ]

    def question(text: str) -> NDArray[numpy.float32]:
        [matrix] = model.encode_query([text])
        vectors: NDArray[numpy.float32] = (
            matrix.float().cpu().numpy().astype(numpy.float32)
        )
        return vectors

    return pictures, question


def patch_file(folder: Path, model_name: str) -> Path:
    """Where one model's patch vectors are saved, beside the store."""
    safe = model_name.replace("/", "--")
    return images_folder(folder) / "patches" / f"{safe}.npz"


def patch_vectors(
    folder: Path,
    pages: list[Page],
    model_name: str,
    embed_pictures: PatchEmbedder,
) -> dict[str, NDArray[numpy.float32]]:
    """Each page's patch vectors, by its picture's name. They are saved
    under the picture's fingerprint, so only a new or changed page is
    embedded again. A page holds about a thousand vectors, too many for a
    JSON file: they go into one NumPy file per model."""
    path = patch_file(folder, model_name)
    made_by = json.dumps({"version": VERSION, "model": model_name})
    saved: dict[str, NDArray[numpy.float32]] = {}
    if path.is_file():
        with numpy.load(path) as stored:
            if str(stored["made_by"]) == made_by:
                saved = {
                    key: stored[key]
                    for key in stored.files
                    if key != "made_by"
                }
    missing = [page for page in pages if page.image.fingerprint not in saved]
    if missing:
        images = images_folder(folder)
        matrices = embed_pictures(
            [images / page.image.name for page in missing]
        )
        for page, matrix in zip(missing, matrices, strict=True):
            saved[page.image.fingerprint] = matrix
        kept = {
            page.image.fingerprint: saved[page.image.fingerprint]
            for page in pages
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.stem + ".partial.npz")
        # Any: savez takes each array as a keyword, whatever its name.
        arrays: dict[str, Any] = {"made_by": numpy.array(made_by), **kept}
        numpy.savez(partial, **arrays)
        partial.replace(path)
    return {page.image.name: saved[page.image.fingerprint] for page in pages}


def max_sim(
    question: NDArray[numpy.float32], page: NDArray[numpy.float32]
) -> float:
    """Late interaction: each token of the question finds the patch of the
    page closest to it, and the score adds up those best cosines. A
    question of more tokens can score higher, so compare scores only for
    one question."""
    cosines = question @ page.T  # a row per token, a column per patch
    return float(cosines.max(axis=1).sum())


def rank_patches(
    question: NDArray[numpy.float32],
    vectors: dict[str, NDArray[numpy.float32]],
    pages: list[Page],
    groups: list[str],
) -> list[Found]:
    """The pages the reader's groups may read, best match first. As in
    every DocQA search, the access filter comes before the ranking."""
    allowed = [page for page in pages if page.access in groups]
    found = [
        Found(page.image, max_sim(question, vectors[page.image.name]))
        for page in allowed
    ]
    return sorted(found, key=lambda item: item.score, reverse=True)


def fuse_pages(rankings: list[list[Found]]) -> list[Found]:
    """Merge several ways' rankings by reciprocal rank fusion: by place,
    never by score, as each way scores on a scale of its own."""
    pictures = {item.picture.name: item.picture for item in rankings[0]}
    names = sorted(pictures)
    numbers = {name: number for number, name in enumerate(names)}
    fused = fuse(
        [[numbers[item.picture.name] for item in found] for found in rankings]
    )
    return [Found(pictures[names[number]], score) for number, score in fused]


@dataclass(frozen=True)
class PageCase:
    """One question, who asks it, the pages that answer it by their
    labels, and its kind: "layer" when the words of the answer are in the
    page's text layer, "pixels" when only the drawn page holds them: in a
    chart, a drawing, a scan or a scan whose hidden text is wrong."""

    question: str
    kind: str
    reader: str
    pages: list[str]


def load_page_cases(path: Path) -> list[PageCase]:
    """The cases of a file of page questions."""
    items = json.loads(path.read_text(encoding="utf-8"))
    return [
        PageCase(
            item["question"],
            item["kind"],
            item.get("reader", "customer"),
            item["pages"],
        )
        for item in items
    ]


def page_place(case: PageCase, found: list[Found], pages: list[Page]) -> int:
    """The place of the first page that answers the case, counted from 1;
    0 when the search did not return one."""
    labels = {page.image.name: page.label for page in pages}
    for place, item in enumerate(found, start=1):
        if labels[item.picture.name] in case.pages:
            return place
    return 0
