import argparse
import contextlib
import io
import json
import os
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast, get_args
from urllib.parse import urlsplit

import psycopg
from anthropic import Anthropic
from dotenv import find_dotenv, load_dotenv
from psycopg.conninfo import conninfo_to_dict
from pydantic import ValidationError

from docqa.abstain import Abstention
from docqa.answers import PROMPTS, Answerer
from docqa.arrange import KEEP, LAYOUTS, ORDERS, compress, in_order
from docqa.calibrate import MIN_KAPPA, PART_NAMES
from docqa.compare import (
    DEFAULT,
    QWEN3,
    SETTINGS,
    allowed_by_reader,
    better_worse,
    meaning_index,
    nearest_allowed,
    score_setting,
    search_lists,
    sign_test,
)
from docqa.conflicts import CLASH, DEPTH, NLI, Clash
from docqa.contract import CONTRACT
from docqa.cost import READ, SPEED, WRITTEN
from docqa.cutoff import (
    FLOOR,
    FLOORS,
    MOST,
    SHARE,
    CutScores,
    cut,
    cut_scores,
)
from docqa.database import (
    build_next,
    count_by_source,
    database_url,
    nearest_parents_in,
    reader_url,
    switch_tables,
    vectors_model,
)
from docqa.declines import LIKELY
from docqa.decompose import SPLITTER
from docqa.distill import TEACHERS
from docqa.evaluate import (
    CUTOFFS,
    FOUND_TOP,
    KINDS,
    RANK_DEPTH,
    SEVERAL,
    Case,
    CaseResult,
    kind_counts,
    labelled,
    load_cases,
    load_results,
    load_unanswerable,
    load_weights,
    near_copies,
    problems,
    rank_scores,
    ranks,
    right,
    save_results,
    search_found,
    verdict,
)
from docqa.fit import SPEED_QUESTION, USER_TOKENS
from docqa.followup import TURNS, read_history, save_turn
from docqa.gate import (
    check,
    load_scores,
    load_thresholds,
    lost_and_gained,
    markdown,
    save_scores,
    summary,
    table,
)
from docqa.generate import (
    INSTRUCTION,
    LOCAL_MODEL,
    LOCAL_TOKENS,
    QUOTE_TOKENS,
    QUOTED_INSTRUCTION,
    ask_model,
    cited_sources,
    generate,
    generate_local,
)
from docqa.generate import build_prompt as build_answer_text
from docqa.ingest import (
    ACCESS_FILE,
    Metadata,
    Passage,
    read_access,
    read_file,
    readable_files,
    skip_reason,
    skipped_files,
    to_markdown,
    without_duplicates,
)
from docqa.judge import JUDGE, STYLES, Judgement
from docqa.links import (
    LINK_TOKENS,
    LINKER,
    LINKS_FILE,
    UNKNOWN,
    WRONG,
    Link,
    link_verdict,
    propose_links,
    read_link_file,
    score_links,
)
from docqa.links import RIGHT as LINK_RIGHT
from docqa.models import (
    MODELS,
    gigabytes,
    hub_differences,
    licence_of,
    licence_problems,
    model_change,
)
from docqa.offline import (
    OfflineError,
    go_offline,
    is_offline,
    on_this_computer,
    refuse_hosted,
)
from docqa.page_answers import (
    ANSWER_PAGES,
    ANSWER_TOKENS,
    FORMS,
    PageAnswer,
    PageAnswerCase,
    Reader,
    SavedAnswers,
    answer_key,
    check_each,
    check_pages,
    load_page_answer_cases,
    page_answer_result,
    page_content,
    read_anthropic,
    read_google,
    read_openai,
)
from docqa.pages import (
    PAGE_INSTRUCTION,
    PAGE_TOKENS,
    PATCH_MODEL,
    Page,
    fuse_pages,
    images_folder,
    load_page_cases,
    page_place,
    patch_model,
    patch_vectors,
    rank_patches,
    read_pages,
)
from docqa.pairs import own_names
from docqa.pairwise import BothOrders, Comparison
from docqa.parents import children, nearest_parents
from docqa.pictures import (
    DESCRIBER,
    DESCRIPTION_TOKENS,
    SPACE_MODEL,
    Found,
    Picture,
    descriptions,
    first_place,
    fuse_found,
    load_picture_cases,
    picture_scores,
    rank,
    read_pictures,
    space_model,
    space_vectors,
    vision_model,
)
from docqa.pictures import INSTRUCTION as PICTURE_INSTRUCTION
from docqa.pictures import TOP as PICTURE_TOP
from docqa.placers import ADAPTER, PLACERS, SHOWN, WORDS
from docqa.project import (
    CONFLICTS,
    DOCUMENTS,
    GOALS,
    HELD_OUT,
    QUESTIONS,
    SEALED,
    TARGETS,
    Targets,
    cases_needed,
    draw,
    faults,
    read_items,
    seals,
    write_items,
)
from docqa.providers import (
    HOSTED,
    KEYS,
    PROVIDERS,
    Hosted,
    anthropic_client,
    ask_anthropic,
    ask_google,
    ask_openai,
    google_client,
    has_key,
    openai_client,
)
from docqa.quality import NAMES as QUALITY_NAMES
from docqa.quality import Grading
from docqa.quantise import GROUP, describe
from docqa.readers import READERS, allowed_numbers
from docqa.rerank import (
    RERANK_DEPTH,
    RERANKER,
    LazyReranker,
    load_pair_scores,
    load_reranker,
    rerank,
    save_pair_scores,
    scores_made_by,
    scores_path,
)
from docqa.review import ALL_FOUR
from docqa.rewrite import CHANGES, REWRITER
from docqa.route import NONE, PARTS, ROUTER, SURE, SURES
from docqa.search import (
    FUSE_DEPTH,
    bm25_search,
    build_bm25,
    build_index,
    fuse,
    search,
)
from docqa.server import (
    SERVER,
    SPEED_RUNS,
    ServedModel,
    ServerError,
    ask_server,
    connect_many,
    connect_server,
    embed_server,
    measure_server,
    served_model,
)
from docqa.similarity import nearest
from docqa.sql import (
    SQL_MODEL,
    SQL_SETTINGS,
    SQL_TOKENS,
    Result,
    build_answer_prompt,
    build_sql_prompt,
    read_attacks,
    read_sql,
    read_sql_cases,
    result_text,
    run_checked,
    same_rows,
)
from docqa.store import load_store, refresh, store_path, stored_passages
from docqa.synthetic import QUESTION_TOKENS, draft_cases
from docqa.tables import TABLES, load_tables
from docqa.teach import PUPILS
from docqa.tool import CHOOSER, MOST_SEARCHES, STARTS, Searched
from docqa.tune import RANK as TUNE_RANK
from docqa.tune import RATE as TUNE_RATE
from docqa.tune import ROUNDS as TUNE_ROUNDS
from docqa.tune_search import (
    LABELS,
    RERANKER_RATE,
    SCALE,
    SCORES,
    SEARCH_MODEL,
    SEARCH_RATE,
    SMALL_RERANKER,
)
from docqa.users import Users, users_path
from docqa.versions import Part
from docqa.where import BOTH as PLACE_BOTH
from docqa.where import ORDER as PLACE_ORDER
from docqa.where import (
    PLACER,
    PLACES,
    TABLE_SOURCE,
    build_query_prompt,
    data_only,
)
from docqa.where import SURE as PLACE_SURE
from docqa.where import SURES as PLACE_SURES
from docqa.where import TABLES as PLACE_TABLES
from docqa.where import TEXT as PLACE_TEXT

# Only for the type checker: importing sentence_transformers loads
# PyTorch, which ingest and keyword search do not need.
if TYPE_CHECKING:
    from openai import OpenAI
    from peft import PeftModel
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from docqa.compare import SettingScores
    from docqa.distill import Ask
    from docqa.examples import Example
    from docqa.pairs import Pair
    from docqa.review import Paired
    from docqa.runs import Moved, Run


def read_cases(path: Path) -> list[Case]:
    """The cases in a file; stop with a message when it cannot be read or
    a case lacks a field."""
    try:
        return load_cases(path)
    except OSError as error:
        sys.exit(f"docqa: cannot read {path}: {error.strerror}")
    except ValueError as error:
        sys.exit(f"docqa: {path} is not valid JSON: {error}")
    except KeyError as error:
        sys.exit(f"docqa: a case in {path} has no {error}")


def check_folder(folder: Path) -> None:
    """Stop with a message when folder is not a folder."""
    if not folder.is_dir():
        sys.exit(f"docqa: {folder} is not a folder")


# The port docqa serve listens on, unless --port says another.
PORT = 8000


def serve(folder: Path, port: int, server: str | None = None) -> None:
    """Answer HTTP requests over folder's passages until Ctrl + C. With the
    address of an inference server, that server writes the local answers."""
    # Imported here, so no other command waits for the web server's code.
    import uvicorn

    from docqa.api import ServerModels, create_app

    read_store(folder)
    models = None
    if server:
        try:
            models = ServerModels(*open_server(server))
        except ServerError as error:
            sys.exit(f"docqa: {error}")
    # The hosted models' keys, from .env, as every other command reads
    # them: POST /ask answers 503 for a model whose key is missing.
    load_dotenv(find_dotenv(usecwd=True))
    if not Users(users_path(folder)).listed():
        print(
            "docqa: no users yet, so every request but GET /health gets "
            f"401; add one with: docqa user add NAME --documents {folder}",
            file=sys.stderr,
        )
    # 127.0.0.1 is this computer alone. A token crosses the network as
    # plain text over http://, so the server stays here until it sits
    # behind HTTPS.
    uvicorn.run(create_app(folder, models), host="127.0.0.1", port=port)


def contract_command(
    action: str,
    folder: Path,
    contract: Path,
    reply: Path | None,
    operation: str,
    status: int,
) -> None:
    """docqa contract: write the API's description to openapi.json, check
    a saved reply against it, or list its routes."""
    from docqa.contract import contract_text, operations_of, reply_problems

    if action == "write":
        from docqa.api import create_app

        read_store(folder)
        text = contract_text(create_app(folder).openapi())
        old = (
            contract.read_text(encoding="utf-8") if contract.exists() else ""
        )
        contract.write_text(text, encoding="utf-8")
        what = "unchanged" if text == old else "written"
        print(f"docqa: {contract.as_posix()} {what}", file=sys.stderr)
        return
    if action == "routes":
        # A file to read may come as REPLY: an older description, say.
        source = reply or contract
        description = json.loads(source.read_text(encoding="utf-8"))
        for line in operations_of(description):
            print(line.rstrip())
        return
    if reply is None or not operation:
        sys.exit("docqa: contract check needs REPLY and --operation")
    description = json.loads(contract.read_text(encoding="utf-8"))
    body = json.loads(reply.read_text(encoding="utf-8"))
    problems = reply_problems(description, operation, status, body)
    for problem in problems:
        print(f"docqa: {problem}", file=sys.stderr)
    if problems:
        sys.exit(1)
    print(
        f"{reply.as_posix()} keeps to {operation} {status} in "
        f"{contract.as_posix()}"
    )


def user_command(folder: Path, action: str, name: str, reader: str) -> None:
    """docqa user: add a user and print their token, end one, or list them
    all."""
    check_folder(folder)
    users = Users(users_path(folder))
    if action == "add":
        if not name:
            sys.exit("docqa: user add needs a NAME")
        token = users.add(name, "staff" if reader == "staff" else "customer")
        # The token alone on standard output, so a shell can keep it in a
        # variable; the advice goes to standard error.
        print(token)
        print(
            f"docqa: added {name} ({reader}); this token is shown once and "
            "replaces any earlier one",
            file=sys.stderr,
        )
    elif action == "remove":
        if not users.remove(name):
            sys.exit(f"docqa: no user called {name}")
        print(f"docqa: {name}'s token no longer works", file=sys.stderr)
    else:
        for user in users.listed():
            print(f"{user.name:<12} {user.reader}")


def feedback_command(folder: Path, drafts: Path | None) -> None:
    """docqa feedback: count the ratings readers gave each model, and show
    every answer marked wrong; with drafts, add a draft eval case to that
    file for each question marked wrong that no case file beside it asks
    yet."""
    from docqa.feedback import (
        DRAFT_KIND,
        Ratings,
        drafts_from,
        feedback_path,
        known_questions,
    )

    check_folder(folder)
    stored: list[dict[str, Any]] = []
    if drafts is not None and drafts.exists():
        stored = json.loads(drafts.read_text(encoding="utf-8"))
        # Drafts in a file of labelled cases would stop docqa eval and the
        # Evals workflow on their unknown kind: they need a file of their
        # own.
        if any(case.get("kind") != DRAFT_KIND for case in stored):
            sys.exit(
                f"docqa: {drafts.as_posix()} holds labelled cases; write "
                "the drafts to a file of their own, such as "
                "../evals/feedback.json"
            )
    rated = Ratings(feedback_path(folder)).listed()
    if not rated:
        sys.exit(
            f"docqa: no ratings yet in {feedback_path(folder).as_posix()}"
        )
    counts: dict[str, dict[str, int]] = {}
    for entry in rated:
        by_rating = counts.setdefault(entry["model"], {"up": 0, "down": 0})
        by_rating[entry["rating"]] += 1
    width = max(len("model"), *(len(model) for model in counts))
    print(f"{'model':<{width}}  {'up':>4}  {'down':>4}")
    for model, by_rating in sorted(counts.items()):
        print(
            f"{model:<{width}}  {by_rating['up']:>4}  {by_rating['down']:>4}"
        )
    for entry in rated:
        if entry["rating"] != "down":
            continue
        print()
        print(f"down  {entry['model']}  {entry['rated'][:10]}")
        print_wrapped(f"question: {entry['question']}", "      ")
        print_wrapped(f"answer: {entry['answer']}", "      ")
        if entry["note"]:
            print_wrapped(f"note: {entry['note']}", "      ")
    if drafts is None:
        return
    new, skipped = drafts_from(rated, known_questions(drafts.parent))
    print()
    for question, name in skipped.items():
        print(f"already in {name}: {question}")
    if not new:
        print(f"no new drafts for {drafts.as_posix()}")
        return
    drafts.write_text(
        json.dumps(stored + new, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    word = "draft" if len(new) == 1 else "drafts"
    print(
        f"{len(new)} new {word} in {drafts.as_posix()}: give each its "
        "kind, passages, must and points, then move it into the eval set"
    )


def stream(url: str, question: str, model: str, token: str) -> None:
    """Print a served answer piece by piece, as POST /ask/stream sends it,
    then its sources and when the passages, the first piece and the end
    came."""
    from docqa.sse import StreamError, stream_answer

    shown = []

    def show(piece: str) -> None:
        # flush: the piece goes to the screen now, not when a line ends.
        print(piece, end="", flush=True)
        shown.append(piece)

    if not token:
        sys.exit(
            "docqa: no token; pass --token or set DOCQA_TOKEN "
            "(docqa user add prints one)"
        )
    body = {"question": question, "model": model}
    try:
        finished, timings = stream_answer(
            f"{url}/ask/stream", body, token, show
        )
    except StreamError as error:
        if shown:
            # End the half-written answer's line before the error.
            print()
        sys.exit(f"docqa: {error}")
    except OSError as error:
        sys.exit(f"docqa: no server at {url}: {error}")

    def seconds(value: float | None) -> str:
        return "none came" if value is None else f"{value:.2f} s"

    print()
    print()
    print(f"Sources:     {', '.join(finished['sources']) or 'none'}")
    print(f"Cached:      {'yes' if finished['cached'] else 'no'}")
    print(f"Passages:    {seconds(timings.passages)}")
    print(f"First token: {seconds(timings.first_token)}")
    pieces = "piece" if timings.pieces == 1 else "pieces"
    print(
        f"Whole:       {seconds(timings.whole)} ({timings.pieces} {pieces})"
    )


def read_store(folder: Path) -> list[Passage]:
    """The passages ingest saved for folder, each text once."""
    check_folder(folder)
    entries = load_store(store_path(folder))
    if not entries:
        sys.exit(f"docqa: nothing ingested yet; run: docqa ingest {folder}")
    passages, _ = without_duplicates(stored_passages(entries))
    return passages


def child_vectors(
    folder: Path,
    passages: list[Passage],
    model: SentenceTransformer,
    model_name: str,
) -> tuple[list[list[float]], list[int]]:
    """Every child's vector, each made from the child's context line and
    its text, and the number of each child's parent. Lines and vectors
    saved by an earlier run are used again."""
    # Imported here, so ingest and keyword search never wait for PyTorch.
    from docqa.context import context_lines, contextual
    from docqa.embed import passage_vectors

    chunks, parents = children(passages)
    lines, written = context_lines(folder, passages, chunks)
    if written:
        word = "line" if written == 1 else "lines"
        print(f"wrote {written} context {word}", file=sys.stderr)
    vectors, embedded = passage_vectors(
        model, model_name, folder, contextual(chunks, lines), "children"
    )
    if embedded:
        word = "chunk" if embedded == 1 else "chunks"
        print(f"embedded {embedded} {word}", file=sys.stderr)
    return vectors, parents


def check_vectors_model(connection: psycopg.Connection, model: str) -> None:
    """Stop when the database holds vectors of another embedding model:
    a question embedded by one model finds nothing true among another's
    vectors, though both have 384 numbers."""
    try:
        stored = vectors_model(connection)
    except psycopg.errors.UndefinedColumn:
        sys.exit(
            "docqa: the database holds vectors from before DocQA saved "
            "which model made them; run: docqa db"
        )
    if stored is not None and stored != model:
        sys.exit(
            f"docqa: the database holds vectors of {stored}, not {model}; "
            "run: docqa db"
        )


def open_server(url: str) -> tuple[OpenAI, ServedModel]:
    """The connection to an inference server and the model it runs, or a
    line that says what is wrong with it."""
    host = urlsplit(url).hostname
    if is_offline() and not on_this_computer(host):
        sys.exit(
            f"docqa: --offline needs a server on this computer, not {host}"
        )
    client = connect_server(url)
    try:
        return client, served_model(client)
    except ServerError as error:
        sys.exit(f"docqa: {error}")


def ask_or_stop(client: OpenAI, model: ServedModel, prompt: str) -> str:
    """The served model's answer, or stop with what the server said."""
    try:
        return ask_server(client, model, prompt, LOCAL_TOKENS)
    except ServerError as error:
        sys.exit(f"docqa: {error}")


def answerer(
    local: bool,
    instruction: str = INSTRUCTION,
    provider: str | None = None,
    model: str = LOCAL_MODEL,
    bits: int = 16,
    group: int = GROUP,
    server: str | None = None,
) -> Callable[[str, list[Passage]], str]:
    """A function that answers a question from passages with the given
    instruction: Claude through Anthropic's SDK, the provider's hosted
    model through its own SDK when one is named (ask --tables --provider),
    the model an inference server runs when server gives its address, or
    with local, the open-weight model on this computer, model, its
    weights rounded to bits with group weights to a scale when bits is
    under 16."""
    if server:
        connection, served = open_server(server)
        return lambda question, passages: ask_or_stop(
            connection,
            served,
            build_answer_text(question, passages, instruction),
        )
    if provider:
        asker = hosted_asker(provider, "answer with --local")
        return lambda question, passages: asker(
            "", build_answer_text(question, passages, instruction), 1000
        )
    if local:
        # Imported here, so nothing else waits for PyTorch.
        from docqa.context import load_generator

        # Two bytes a weight: about 4 GB of memory for Qwen3 1.7B
        # instead of 8.
        generator = load_generator(model, dtype="bfloat16")
        if bits < 16:
            from docqa.quantise import quantise_model

            quantise_model(generator[1], bits, group)
        return lambda question, passages: generate_local(
            generator, question, passages, instruction
        )
    refuse_hosted("anthropic")
    load_dotenv(find_dotenv(usecwd=True))
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        sys.exit(
            "docqa: ANTHROPIC_API_KEY is not set; put it in a .env file, "
            "or answer with --local"
        )
    client = anthropic_client()
    return lambda question, passages: generate(
        client, question, passages, instruction
    )


def evaluate_cases(options: argparse.Namespace) -> None:
    """Run every case three ways: search alone, the model alone with the
    passages the case names, and the whole pipeline. Print a line for
    each case, then the counts."""
    # Imported here, so ingest and keyword search never wait for PyTorch.
    from docqa.embed import MODEL, embed_question, load_model

    if options.ranks and not options.search_only:
        sys.exit("docqa: --ranks measures search alone; add --search-only")
    if options.server and (options.local or options.search_only):
        sys.exit(
            "docqa: --server answers with the model the server runs; leave "
            "out --local and --search-only"
        )
    if options.model and not options.local:
        sys.exit("docqa: --model names a local model; add --local")
    if options.bits != 16 and not options.local:
        sys.exit("docqa: --bits rounds a local model's weights; add --local")
    if options.save and (
        options.search_only or not (options.local or options.server)
    ):
        sys.exit(
            "docqa: --save keeps a local model's answers; add --local or "
            "--server and leave out --search-only"
        )
    # Asked first, so a server that is not running stops the eval before
    # any model loads.
    served = open_server(options.server)[1] if options.server else None
    cases = read_cases(options.cases)
    passages = read_store(options.documents)
    # A wrong label would score search wrongly, so a set with a mistake
    # stops here, before any model loads.
    for problem in problems(cases, passages):
        sys.exit(f"docqa: {problem}")
    # A case with no patterns would score every answer right.
    unchecked = [case for case in cases if not case.must]
    if unchecked and not options.search_only:
        sys.exit(
            f"docqa: {len(unchecked)} of {len(cases)} cases have no "
            "patterns for the answer; run them with --search-only"
        )
    model = load_model(MODEL)
    # The search is the same whichever model answers, so the reranker's
    # scores are saved as docqa compare saves them: a second run, with
    # another model, reads none of its pairs again and never loads the
    # reranker. rerank only calls predict, which LazyReranker has.
    reranker = (
        cast("CrossEncoder", LazyReranker(load_reranker))
        if options.rerank
        else None
    )
    scores_file = scores_path(options.documents, RERANKER)
    made_by = scores_made_by(RERANKER) if reranker else {}
    saved = load_pair_scores(scores_file, made_by) if reranker else {}
    saved_before = len(saved)
    answer = (
        None
        if options.search_only
        else answerer(
            options.local,
            model=options.model or LOCAL_MODEL,
            bits=options.bits,
            group=options.group,
            server=options.server,
        )
    )
    load_dotenv(find_dotenv(usecwd=True))
    counts = {"found": 0, "given": 0, "whole": 0}
    found_by_kind = kind_counts([])
    verdicts: dict[str, int] = {}
    searched: list[tuple[Case, list[Passage]]] = []
    results_by_case: list[CaseResult] = []
    # --ranks reads deeper than ask does, to see how far down a missed
    # passage sits; found still means the first FOUND_TOP.
    depth = RANK_DEPTH if options.ranks else FOUND_TOP
    try:
        with psycopg.connect(database_url()) as connection:
            check_vectors_model(connection, MODEL)
            if answer is not None:
                print("search  given  whole  question")
            elif options.ranks:
                print("rank  question")
            for case in cases:
                question = embed_question(model, case.question)
                ranked = nearest_parents_in(
                    connection,
                    question,
                    RERANK_DEPTH if reranker else depth,
                    groups=READERS[case.reader],
                )
                if reranker:
                    ranked = rerank(
                        reranker,
                        case.question,
                        [
                            (number, passages[number - 1])
                            for number, _ in ranked
                        ],
                        saved,
                    )[:depth]
                listed = [passages[number - 1] for number, _ in ranked]
                searched.append((case, listed))
                results = listed[:FOUND_TOP]
                was_found = search_found(case, results)
                counts["found"] += was_found
                found_by_kind[case.kind] += was_found
                mark = "found " if was_found else "missed"
                if options.ranks:
                    places = ranks(case, listed)
                    place = str(places[0]) if places else "-"
                    print(f"{place:>4}  {case.question}")
                    continue
                if answer is None:
                    print(f"{mark}  {case.question}")
                    continue
                given = answer(case.question, labelled(passages, case))
                whole = answer(case.question, results)
                given_right = right(given, case)
                whole_right = right(whole, case)
                counts["given"] += given_right
                counts["whole"] += whole_right
                results_by_case.append(
                    CaseResult(
                        case.question, was_found, given_right, whole_right
                    )
                )
                name = verdict(was_found, whole_right)
                verdicts[name] = verdicts.get(name, 0) + 1
                marks = [
                    "right" if mark else "wrong"
                    for mark in (given_right, whole_right)
                ]
                print(f"{mark}  {marks[0]}  {marks[1]}  {case.question}")
                if options.answers:
                    # One line each: the answers' own line breaks would
                    # break up the table.
                    print(f"        given: {' '.join(given.split())}")
                    print(f"        whole: {' '.join(whole.split())}")
            if len(saved) > saved_before:
                save_pair_scores(scores_file, made_by, saved)
    except psycopg.OperationalError as error:
        sys.exit(f"docqa: cannot reach the database: {error}")
    except psycopg.ProgrammingError:
        sys.exit("docqa: no vectors in the database yet; run: docqa db")
    total = len(cases)
    print(f"search found the passage: {counts['found']} of {total}")
    # By kind, so a kind search handles badly shows even when the total
    # looks fine.
    for kind, cases_of_kind in kind_counts(cases).items():
        if cases_of_kind:
            print(f"  {kind:<12} {found_by_kind[kind]:>2} of {cases_of_kind}")
    if options.ranks:
        print_rank_scores(searched)
    if answer is None:
        return
    print(f"model right, given the passage: {counts['given']} of {total}")
    print(f"whole pipeline right: {counts['whole']} of {total}")
    order = ["works", "model failed", "search missed", "right without it"]
    print(", ".join(f"{name} {verdicts.get(name, 0)}" for name in order))
    name = options.model or LOCAL_MODEL
    weights = describe(options.bits, options.group)
    if served:
        name, weights = served.name, served.weights or "weights not named"
        print(f"answered by {name}, {weights}, at {options.server}")
    elif options.local:
        kept = "" if options.bits == 16 else f", {weights}"
        print(f"answered by {name}{kept}")
    if options.save:
        save_results(options.save, name, results_by_case, weights)
        print(f"saved to {options.save}")


def compare_models(options: argparse.Namespace) -> None:
    """Put two saved runs of docqa eval side by side: for the answers
    given the case's passages and for the whole pipeline, how many each
    model got right, the change in the share right, how many cases the
    second fixed and broke, the chance of a split that uneven, and the 95%
    interval of the change."""
    from docqa.noise import DRAWS

    first_model, first = load_results(options.first)
    second_model, second = load_results(options.second)
    rows = []
    try:
        for measure in ("given", "whole"):
            change = model_change(first, second, measure)
            rows.append(
                [
                    measure,
                    f"{change.first} of {len(first)}",
                    f"{change.second} of {len(second)}",
                    f"{(change.second - change.first) / len(first):+.2f}",
                    str(change.fixed),
                    str(change.broken),
                    f"{change.chance:.3f}",
                    f"{change.low:+.2f} to {change.high:+.2f}",
                ]
            )
    except ValueError as error:
        sys.exit(f"docqa: {error}")
    print(f"first:  {first_model}, {load_weights(options.first)}")
    print(f"second: {second_model}, {load_weights(options.second)}")
    print_table(
        [
            "",
            "first",
            "second",
            "change",
            "fixed",
            "broken",
            "chance",
            "95% interval",
        ],
        rows,
    )
    print(
        "fixed: right only with the second model; broken: right only with "
        "the first"
    )
    print("chance: how often fair coins split the moved cases this unevenly")
    print(f"95% interval: the middle 95% of the change over {DRAWS} draws")


def show_quantised(options: argparse.Namespace) -> None:
    """Load a local model in 16 bits and print, for its weights kept in 16
    bits, in 8 and 4 bits with group weights to a scale, and in 4 bits with
    one scale a row, the memory they take and how far rounding moved them.
    The model is only measured: nothing is written."""
    # Imported here, so nothing else waits for PyTorch.
    from docqa.context import load_generator
    from docqa.quantise import WEIGHT_BYTES, quantise_model

    name = options.model or LOCAL_MODEL
    _, model = load_generator(name, dtype="bfloat16")
    settings = [(8, options.group), (4, options.group), (4, 0)]
    results = [
        quantise_model(model, bits, group, write=False)
        for bits, group in settings
    ]
    weights = results[0].quantised + results[0].kept
    print(
        f"{name}: {weights / 1e9:.2f} billion weights in memory, "
        f"{results[0].quantised / 1e9:.2f} billion in linear layers"
    )
    rows = [["16 bits", f"{weights * WEIGHT_BYTES / 1e9:.2f}", "-"]]
    rows += [
        [
            describe(result.bits, result.group),
            f"{result.gigabytes:.2f}",
            f"{result.error:.1%}",
        ]
        for result in results
    ]
    print_table(["weights", "GB", "error"], rows)
    print("error: how far rounding moved a weight, as a share of its size")


def found_for(
    options: argparse.Namespace, passages: list[Passage], asked: list[str]
) -> dict[str, list[Passage]]:
    """What the search of docqa ask --rerank puts in the prompt for each
    question: its first --found passages, among those staff may read."""
    everything = set(range(1, len(passages) + 1))
    searching = argparse.Namespace(model=None, documents=options.documents)
    with contextlib.redirect_stderr(io.StringIO()):
        search = text_search(searching, passages, everything)
        return {
            question: [
                passages[number - 1]
                for number, _ in search(question)[: options.found]
            ]
            for question in asked
        }


def teach_model(options: argparse.Namespace) -> None:
    """Fine-tune a small open model on facts from the documents and print,
    after every round, how many answers have the shape of the training and
    how many are right; then the same with the passage in the prompt,
    before and after training. Nothing is saved."""
    # Imported here, so nothing else waits for PyTorch.
    from docqa import teach
    from docqa.context import load_generator

    if options.rounds < 1 or options.layers < 1:
        sys.exit("docqa: --rounds and --layers start at 1")
    if options.found < 0:
        sys.exit("docqa: --found starts at 0")
    taught, other = teach.load_facts(options.facts)
    public = read_access(options.documents)
    passages = [
        passage
        for path in readable_files(options.documents)
        for passage in read_file(path, public)
    ]
    own = {fact: teach.passage_of(fact, passages) for fact in taught + other}
    # What each question brings into the prompt: the one right passage, or
    # what DocQA's search finds. The search is done, and its two models are
    # gone from memory, before the model to train is loaded.
    found: dict[str, list[Passage]] = {}
    if options.found:
        asked = [fact.asked for fact in taught + other]
        if options.passages:
            asked += [one for fact in taught for one in fact.questions]
        found = found_for(options, passages, asked)
        held = sum(own[fact] in found[fact.asked] for fact in own)
        print(
            f"the search finds the right passage among {options.found} for"
            f" {held} of {len(own)} questions"
        )

    def brings(fact: teach.Fact) -> list[Passage]:
        """The passages in the prompt of the fact's test question."""
        return found[fact.asked] if found else [own[fact]]

    pairs = teach.training_pairs(
        taught, passages if options.passages else [], found
    )
    name = options.model or teach.PUPILS[0]
    # On the processor and with 32 bits a weight: one step of training is
    # too small a change for 16, and macOS stops a program that trains on
    # the chip's graphics part while the screen needs it.
    generator = load_generator(name)
    part, total = teach.open_layers(generator[1], options.layers)
    print(
        f"{name}: training may change {part / 1e6:,.0f} million of"
        f" {total / 1e6:,.0f} million weights"
    )
    print(
        f"{len(pairs)} examples: {len(taught)} facts, each asked in"
        f" {len(taught[0].questions)} ways"
        + (", each with its passage" if options.passages else "")
    )

    # Where each fact stands today, and after its document has changed.
    now = [
        teach.with_passages(
            fact.asked,
            [
                teach.changed(passage, fact.change)
                if passage == own[fact]
                else passage
                for passage in brings(fact)
            ],
        )
        for fact in taught
        if fact.change
    ]
    old = [fact.must for fact in taught]
    new = [fact.change.must for fact in taught if fact.change]
    musts = old, [fact.must for fact in other]
    shape = teach.shape_prompt(read=False), teach.shape_prompt(read=True)

    def alone(before: list[dict[str, str]] | None) -> list[teach.Marks]:
        """The marks with the question alone in the prompt."""
        return [
            teach.mark(
                generator, [fact.asked for fact in facts], must, before
            )
            for facts, must in zip((taught, other), musts, strict=True)
        ]

    def read(before: list[dict[str, str]] | None) -> list[teach.Marks]:
        """The marks with the passage in the prompt."""
        return [
            teach.mark(
                generator,
                [
                    teach.with_passages(fact.asked, brings(fact))
                    for fact in facts
                ],
                must,
                before,
            )
            for facts, must in zip((taught, other), musts, strict=True)
        ]

    def after_a_change(
        before: list[dict[str, str]] | None,
    ) -> tuple[list[str], tuple[str, ...]]:
        """How many answers say the new fact and how many the old one,
        with the changed passage in the prompt, and the answers."""
        marks = teach.mark(generator, now, new, before)
        kept = sum(
            teach.says(text, must)
            for text, must in zip(marks.answers, old, strict=True)
        )
        counts = [f"{count} of {len(now)}" for count in (marks.right, kept)]
        return counts, marks.answers

    def cells(marks: list[teach.Marks]) -> list[str]:
        """The shape over both groups, then each group's right
        answers."""
        shaped = sum(group.shape for group in marks)
        return [f"{shaped} of {sum(group.asked for group in marks)}"] + [
            f"{group.right} of {group.asked}" for group in marks
        ]

    print("asking before the training ...", file=sys.stderr, flush=True)
    heads = ["shape", "taught", "never taught"]
    rows = [["not trained", "-", *cells(alone(None))]]
    asked_for = cells(alone(shape[0]))
    read_before = cells(read(shape[1]))
    changed_before, _ = after_a_change(shape[1])
    last: list[teach.Marks] = []
    for number, loss in enumerate(
        teach.train(generator, pairs, options.rounds), start=1
    ):
        last = alone(None)
        marks = cells(last)
        rows.append([f"round {number}", f"{loss:.3f}", *marks])
        print(
            f"round {number} of {options.rounds}: {marks[0]} in the shape,"
            f" {marks[1]} taught facts right",
            file=sys.stderr,
            flush=True,
        )
    print("\nthe question alone")
    print_table(["", "loss", *heads], rows)
    print("\nnot trained, but shown three examples in the prompt")
    print_table(heads, [asked_for], labels=0)
    prompt = (
        f"with the {options.found} passages the search finds in the prompt"
        if options.found
        else "with the passage in the prompt"
    )
    print(f"\n{prompt}")
    names = ["not trained, three examples", "trained"]
    print_table(
        ["", *heads],
        [[names[0], *read_before], [names[1], *cells(read(None))]],
    )
    changed_after, texts = after_a_change(None)
    whose = "a" if options.found else "its"
    print(f"\n{prompt}, after {whose} document changed")
    print_table(
        ["", "says the new fact", "says the old fact"],
        [[names[0], *changed_before], [names[1], *changed_after]],
    )
    if options.each:
        print("\nthe trained model on facts it was never taught")
        for fact, text in zip(other, last[1].answers, strict=True):
            print(f"  {fact.asked}\n    {text}")
        print("\nthe trained model, with the changed passage")
        for fact, text in zip(taught, texts, strict=True):
            words = fact.change.new if fact.change else ""
            print(f"  now {' '.join(words.split())}: {fact.asked}")
            print(f"    {text}")


def show_fit(options: argparse.Namespace) -> None:
    """Print the memory a model needs, its weights once and its context
    for every user, and stop with an error when that is more than is
    free. It reads the model's config.json and downloads no weights."""
    # Imported here, so nothing else waits for PyTorch.
    from docqa.fit import LISTS, NUMBER_BYTES, Fit, read_model

    name = options.model or LOCAL_MODEL
    if options.users < 1 or options.tokens < 1:
        sys.exit("docqa: --users and --tokens start at 1")
    try:
        weights, context = read_model(name, options.bits, options.group)
    except ValueError as error:
        sys.exit(f"docqa: cannot work out {name}: {error}")
    except OSError:
        sys.exit(
            f"docqa: cannot read the config of {name} from Hugging Face; "
            "check the name and the connection, and whether its licence "
            "must be accepted there first"
        )
    if options.tokens > context.longest:
        sys.exit(
            f"docqa: {name} holds at most {context.longest:,} tokens in one "
            f"conversation, not {options.tokens:,}"
        )
    fit = Fit(
        weights=weights.gigabytes,
        each=context.gigabytes(options.tokens),
        users=options.users,
        free=options.free,
    )
    many = "user" if options.users == 1 else "users"
    print(f"{name}, {describe(options.bits, options.group)}")
    print(
        f"one token: {context.layers} layers x {context.heads} heads x "
        f"{context.size} numbers x {LISTS} x {NUMBER_BYTES} bytes = "
        f"{context.bytes_per_token:,} bytes"
    )
    print_table(
        ["memory", "GB"],
        [
            ["weights, once", f"{fit.weights:.2f}"],
            [
                f"context, {options.users:,} {many} x "
                f"{options.tokens:,} tokens",
                f"{fit.context:.2f}",
            ],
            ["needed", f"{fit.needed:.2f}"],
            ["free", f"{fit.free:.2f}"],
        ],
    )
    print(
        f"room for {fit.most_users:,} at once, {options.tokens:,} tokens each"
    )
    if not fit.fits:
        sys.exit(
            f"docqa: it does not fit: {fit.needed - fit.free:.2f} GB short"
        )
    print("it fits")


def show_speed(options: argparse.Namespace) -> None:
    """Time a local model answering one DocQA prompt for one user, then
    for several at once, and print how fast each user's answer is written
    and how fast the machine writes for all of them."""
    # Imported here, so nothing else waits for PyTorch.
    from docqa.context import chat_text, load_generator
    from docqa.fit import best_device, measure_speed

    if min(options.users) < 1 or options.tokens < 2:
        sys.exit("docqa: --users starts at 1 and --tokens at 2")
    # Any passages do: only the prompt's length matters here.
    passages = read_store(options.documents)[:FOUND_TOP]
    prompt = build_answer_text(SPEED_QUESTION, passages)
    if options.server:
        show_server_speed(options, prompt)
        return
    name = options.model or LOCAL_MODEL
    device = options.device or best_device()
    generator = load_generator(name, dtype="bfloat16")
    generator[1].to(device)  # type: ignore[attr-defined]
    text = chat_text(generator, [{"role": "user", "content": prompt}])
    # The first run on a graphics part also prepares it, so it is not
    # counted.
    measure_speed(generator, text, 1, 2)
    speeds = [
        measure_speed(generator, text, users, options.tokens)
        for users in options.users
    ]
    print(
        f"{name} on {device}: {speeds[0].read:,} tokens read and "
        f"{options.tokens} written for each user"
    )
    print_table(
        ["at once", "first token", "each", "together", "whole", "context"],
        [
            [
                str(speed.users),
                f"{speed.first:.1f} s",
                f"{speed.each:.1f}",
                f"{speed.together:.1f}",
                f"{speed.wait:.1f} s",
                f"{speed.context_bytes / 1e9:.2f} GB",
            ]
            for speed in speeds
        ],
        labels=0,
    )
    print("each, together: tokens a second, for one user and for all")


def show_server_speed(options: argparse.Namespace, prompt: str) -> None:
    """Time the model an inference server runs answering one DocQA prompt
    for one user, SPEED_RUNS times, and print each run."""
    if options.model or options.device:
        sys.exit(
            "docqa: the server chose its model and where it runs; leave out "
            "--model and --device"
        )
    client, served = open_server(options.server)
    try:
        # The first answer also prepares the server, so it is not counted.
        ask_server(client, served, "Say hello.", 2)
        speeds = [
            measure_server(client, served, prompt, options.tokens)
            for _ in range(SPEED_RUNS)
        ]
    except ServerError as error:
        sys.exit(f"docqa: {error}")
    print(
        f"{served.label}: {speeds[0].read:,} tokens read and "
        f"{speeds[0].tokens} written"
    )
    if served.context:
        print(f"memory reserved for {served.context:,} tokens of context")
    print_table(
        ["run", "first token", "tokens a second", "whole"],
        [
            [
                str(number),
                f"{speed.first:.1f} s",
                f"{speed.each:.1f}",
                f"{speed.wait:.1f} s",
            ]
            for number, speed in enumerate(speeds, start=1)
        ],
        labels=0,
    )


def show_load(options: argparse.Namespace) -> None:
    """Send an inference server one question of the evals per user, one
    more every few seconds, and print what the users waited."""
    import asyncio

    from docqa.load import run_load, user_prompts, waits_of

    if options.users < 1 or options.every < 0:
        sys.exit("docqa: --users starts at 1 and --every at 0")
    cases = read_cases(options.cases)
    if options.users > len(cases):
        sys.exit(
            f"docqa: {options.cases} holds {len(cases)} questions, and each "
            "user asks another one"
        )
    client, served = open_server(options.server)
    prompts = user_prompts(
        cases, read_store(options.documents), options.users
    )
    try:
        # The first answer also prepares the server, so it is not counted.
        ask_server(client, served, "Say hello.", 2)
        visits = asyncio.run(
            run_load(
                connect_many(options.server),
                served,
                prompts,
                options.every,
                LOCAL_TOKENS,
            )
        )
    except ServerError as error:
        sys.exit(f"docqa: {error}")
    print(
        f"{served.label}: {options.users} users, one more every "
        f"{options.every:g} s"
    )
    if options.each:
        print_table(
            ["user", "asked at", "first token", "whole answer"],
            [
                [
                    str(number),
                    f"{one.asked:.1f} s",
                    f"{one.first_wait:.1f} s",
                    f"{one.whole_wait:.1f} s",
                ]
                for number, one in enumerate(visits, start=1)
            ],
            labels=0,
        )
    waits = waits_of(visits)
    print_table(
        ["waited for", "middle user", "slowest user"],
        [
            [
                "first token",
                f"{waits.first_middle:.1f} s",
                f"{waits.first_slowest:.1f} s",
            ],
            [
                "whole answer",
                f"{waits.whole_middle:.1f} s",
                f"{waits.whole_slowest:.1f} s",
            ],
        ],
    )
    print(
        f"all done after {waits.done:.1f} s: {waits.written:,} tokens "
        f"written, {waits.together:.0f} a second together"
    )


def check_vectors(options: argparse.Namespace) -> None:
    """Embed the cases' questions and DocQA's children twice, with PyTorch
    and with the model a server runs, and print how alike the two sets
    are and what recall@3 each pair of them gives."""
    client, served = open_server(options.server)
    cases = read_cases(options.cases)
    passages = read_store(options.documents)
    for problem in problems(cases, passages):
        sys.exit(f"docqa: {problem}")
    # Imported here, so nothing else waits for PyTorch.
    from docqa.embed import embed_question, passage_text
    from docqa.similarity import dot

    meaning = meaning_index(SETTINGS["qwen3"], passages, options.documents)
    prompt = str(meaning.model.prompts.get("query") or "")
    asked = [case.question for case in cases]
    own_questions = [embed_question(meaning.model, text) for text in asked]
    try:
        own_way = [prompt + text for text in asked]
        questions = embed_server(client, served, own_way)
        bare = embed_server(client, served, asked)
        texts = [passage_text(text) for text in meaning.texts]
        chunks = embed_server(client, served, texts)
    except ServerError as error:
        sys.exit(f"docqa: {error}")
    if len(chunks[0]) != len(meaning.vectors[0]):
        sys.exit(
            f"docqa: {served.label} gives {len(chunks[0])} numbers a text, "
            f"{QWEN3} {len(meaning.vectors[0])}: they are "
            "not the same model"
        )
    print(f"{QWEN3} in PyTorch")
    print(f"{served.label} at {options.server}")
    rows = []
    for name, ours, theirs in [
        ("questions", own_questions, questions),
        ("chunks", meaning.vectors, chunks),
    ]:
        alike = sorted(
            dot(first, second)
            for first, second in zip(ours, theirs, strict=True)
        )
        rows.append(
            [
                name,
                str(len(alike)),
                f"{alike[0]:.4f}",
                f"{alike[len(alike) // 2]:.4f}",
            ]
        )
    print_table(["cosine", "texts", "lowest", "middle"], rows)
    print()
    allowed = allowed_by_reader(passages)
    served_index = replace(meaning, vectors=chunks)
    rows = []
    for asks, holds, vectors, index in [
        ("PyTorch", "PyTorch", own_questions, meaning),
        ("server", "server", questions, served_index),
        ("server", "PyTorch", questions, meaning),
        ("server, no prompt", "server", bare, served_index),
    ]:
        lists = [
            [
                passages[number - 1]
                for number in nearest_allowed(
                    index, vector, allowed[case.reader], FOUND_TOP
                )
            ]
            for case, vector in zip(cases, vectors, strict=True)
        ]
        scores = score_setting(asks, cases, lists, len(chunks))
        rows.append([asks, holds, f"{scores.recall:.2f}", str(scores.found)])
    print_table(
        ["questions by", "chunks by", "recall@3", f"found, of {len(cases)}"],
        rows,
        labels=2,
    )


def show_ready(options: argparse.Namespace) -> None:
    """Print each model DocQA needs to work with no internet and whether
    its files are here. Stop with an error when one is missing."""
    from docqa.ready import NEEDED, bytes_here, cache_folder

    needed = [
        one
        for one in NEEDED
        if not (options.server and one.name == LOCAL_MODEL)
    ]
    cache = cache_folder()
    width = max(len(one.name) for one in needed)
    missing = 0
    for one in needed:
        size = bytes_here(one.name, cache)
        found = f"{size / 1e9:.2f} GB" if size else "missing"
        missing += not size
        print(f"{one.name:<{width}}  {found:>7}  {one.use}")
    if options.server:
        served = open_server(options.server)[1]
        print(f"{served.label:<{width}}  answers  at {options.server}")
    if missing:
        sys.exit(
            f"docqa: {missing} of {len(needed)} models are not on this "
            "computer; run the command that uses each once, with the "
            "internet on"
        )
    print("ready to work offline")


def show_cost(options: argparse.Namespace) -> None:
    """Print what a month of questions costs on each hosted model and on
    your own server, from how many questions a month yours costs less, and
    how many it can answer."""
    from docqa.cost import (
        PRICES,
        PRICES_CHECKED,
        OwnCost,
        bought,
        break_even,
        most_questions,
        power_cost,
        question_cost,
        rented,
    )

    for option in ("questions", "months", "read", "written", "speed"):
        if getattr(options, option) <= 0:
            sys.exit(f"docqa: --{option} must be more than 0")
    if options.rent is None:
        computer = bought(options.computer, options.months)
    else:
        computer = rented(options.rent)
    own = OwnCost(
        computer,
        power_cost(options.watts, options.kwh),
        options.hours * options.hour_price,
    )
    print(
        f"{options.questions:,} questions a month, each {options.read:g} "
        f"tokens read and {options.written:g} written"
    )
    print()
    print(f"{'hosted (' + PRICES_CHECKED + ')':<27}{'a month':>12}")
    for price in PRICES:
        month = options.questions * question_cost(
            price, options.read, options.written
        )
        print(f"{price.model:<27}{month:>12,.2f}")
    print()
    print(f"{'your own server':<27}{'a month':>12}")
    for name, dollars in [
        ("the computer", own.computer),
        ("electricity", own.power),
        ("people", own.people),
        ("together", own.total),
    ]:
        print(f"{name:<27}{dollars:>12,.2f}")
    print()
    most = most_questions(options.speed, options.written)
    print(f"your server costs less from{'questions':>13}")
    for price in PRICES:
        a_question = question_cost(price, options.read, options.written)
        questions = break_even(own, a_question)
        note = "" if questions <= most else "  more than it can answer"
        print(f"{price.model:<27}{questions:>12,.0f}{note}")
    print(f"{'the most it can answer':<27}{most:>12,.0f}")
    if options.questions > most:
        sys.exit(
            f"docqa: one server at {options.speed:g} tokens a second cannot "
            f"answer {options.questions:,} questions a month"
        )


def list_models(options: argparse.Namespace) -> None:
    """Print every open-weight model DocQA downloads, with its role,
    licence, parameters and the size of its 16-bit files. Then stop with
    an error on a licence nobody reviewed, and with --hub, on a licence or
    size Hugging Face gives differently today."""
    # Two lines a model, so the table stays narrow: the facts on the
    # first, what DocQA uses it for under it.
    width = max(len(model.name) for model in MODELS)
    print(f"{'model':<{width}}  {'licence':<10}  billion     GB")
    for model in MODELS:
        role = model.role
        if model.copy_of:
            role += f"; a copy of {model.copy_of}"
        elif model.review:
            role += "; licence reviewed"
        billions = model.parameters / 1e9
        size = gigabytes(model.parameters)
        print(
            f"{model.name:<{width}}  {licence_of(model, MODELS):<10}  "
            f"{billions:>7.2f}  {size:>5.2f}"
        )
        print(f"  {role}")
    problems = licence_problems(MODELS)
    if options.hub:
        problems += hub_differences(MODELS)
    if problems:
        sys.exit("docqa: " + "\ndocqa: ".join(problems))
    checked = " and Hugging Face agrees" if options.hub else ""
    print(
        f"{len(MODELS)} models, every licence permissive or reviewed{checked}"
    )


def print_rank_scores(searched: list[tuple[Case, list[Passage]]]) -> None:
    """A table of recall, precision and nDCG at each cut-off, then the mean
    reciprocal rank, each averaged over the cases."""
    scores = rank_scores(searched)
    print("            " + "".join(f"{'@' + str(k):>6}" for k in CUTOFFS))
    for name, values in [
        ("recall", scores.recall),
        ("precision", scores.precision),
        ("nDCG", scores.ndcg),
    ]:
        row = "".join(f"{values[k]:>6.2f}" for k in CUTOFFS)
        print(f"{name:<12}{row}")
    print(f"MRR         {scores.mrr:>6.2f}  (first {RANK_DEPTH} results)")


def meaning_search(
    options: argparse.Namespace,
    passages: list[Passage],
    allowed: set[int],
    k: int,
) -> list[tuple[int, float]]:
    """The k passages closest in meaning to the question, best first, among
    the allowed ones: each result is (passage number, cosine)."""
    # Imported here, so a search by keywords never waits for PyTorch.
    from docqa.embed import MODEL, embed_question, load_model

    model_name = options.model or MODEL
    model = load_model(model_name)
    # Search runs on the small children; each found child stands for its
    # parent passage, which the model reads. Each child gets a line on
    # where it sits in its document, in front of its text, before its
    # vector is made.
    vectors, parents = child_vectors(
        options.documents, passages, model, model_name
    )
    question = embed_question(model, options.question)
    # Only the children of passages this reader may read.
    kept_vectors = []
    kept_parents = []
    for vector, parent in zip(vectors, parents, strict=True):
        if parent in allowed:
            kept_vectors.append(vector)
            kept_parents.append(parent)
    return nearest_parents(question, kept_vectors, kept_parents, k=k)


def routed_allowed(
    options: argparse.Namespace, passages: list[Passage], allowed: set[int]
) -> set[int]:
    """--route: the model picks a part among those this reader may read,
    and the search keeps only its passages. It keeps them all when the
    model picks none or is not sure. The choice goes to stderr."""
    from docqa.route import choose, labels_for, narrowed, routed_scores

    labels = labels_for(passages, allowed)
    [scores], _ = routed_scores(
        options.documents, [(options.question, labels)]
    )
    route = choose(scores)
    if route.part:
        where = f"searching {route.part} only"
    elif route.label == NONE:
        where = "searching every part"
    else:
        where = f"below {SURE:g}, searching every part"
    print(
        f"routed: {route.label} {route.probability:.2f}, {where}",
        file=sys.stderr,
    )
    return narrowed(passages, allowed, route)


def placed(options: argparse.Namespace) -> str:
    """ask --tables: the place the question gets, among those this reader
    may use: the text, the tables or both. The ways --placer names decide,
    and two of them have to agree. The choice goes to stderr."""
    from docqa import placers
    from docqa.where import places_for

    doing = {
        PLACE_TEXT: "searching the text",
        PLACE_TABLES: "querying the tables",
        PLACE_BOTH: "searching the text and querying the tables",
    }
    places = places_for(options.reader)
    if len(places) == 1:
        # Nothing to decide, so no model is asked.
        [place] = places
        said = f"{place}, a {options.reader} may not query the tables"
        print(f"place: {said}, {doing[place]}", file=sys.stderr)
        return place
    ways = list(dict.fromkeys(options.placer))
    if len(ways) > 2:
        sys.exit("docqa: --placer takes one way or two")
    adapter = options.documents / placers.ADAPTER
    if placers.TUNED in ways:
        need_adapter(adapter)
    examples: list[Example] = []
    if ways != [placers.PROMPT]:
        for path in placers.TRAINING:
            examples += read_examples(path)
    chosen = []
    for way in ways:
        [scores] = placers.scores_by(
            way,
            options.documents,
            [options.question],
            examples,
            options.placer_model,
            adapter,
        )
        chosen.append(placers.likeliest(way, scores))
    if len(ways) == 2:
        one, two = chosen
        place = placers.agreed(one.place, two.place)
        said = ", ".join(
            f"{way} {one.place} {one.probability:.2f}"
            for way, one in zip(ways, chosen, strict=True)
        )
    else:
        [one] = chosen
        place = one.place
        said = f"{one.label} {one.probability:.2f}"
        if place != one.label:
            said += f", below {PLACE_SURE:g}"
    print(f"place: {said}, {doing[place]}", file=sys.stderr)
    return place


def need_adapter(folder: Path) -> None:
    """Stop, and say how to make one, when no adapter is in the folder."""
    if not (folder / "adapter_config.json").is_file():
        sys.exit(
            f"docqa: no adapter in {folder}; train one with docqa tune --save"
        )


def tables_options(options: argparse.Namespace) -> argparse.Namespace:
    """The options docqa sql takes, from ask's: its question and day, the
    hosted provider when one is named, and the model that writes queries,
    never ask's own answer model."""
    return argparse.Namespace(
        question=options.question,
        today=options.today,
        setting="examples",
        local=options.local,
        model=None,
        provider=options.provider,
        documents=options.documents,
    )


def with_rows(
    options: argparse.Namespace, context: list[Passage]
) -> list[Passage]:
    """ask --tables, when the question needs both places: let the model
    write a query that may use what the passages say, drop the columns it
    only typed, run it behind every wall, print it with its rows, and add
    the rows to the passages as one more. When a wall stops it or it
    fails, the passages stay as they were, and stderr says why."""
    from docqa.where import build_query_prompt, table_passage

    write, done = query_writer(tables_options(options))
    query = data_only(
        read_sql(
            write(
                build_query_prompt(options.question, options.today, context)
            )
        )
    )
    done()
    with connect_reader() as connection:
        result = run_checked(connection, query)
    print(query)
    print()
    print(result_text(result))
    print()
    if result.error:
        why = STOPPED.get(result.wall or "", "the database refused it")
        print(
            f"tables: {why}; answering from the passages only",
            file=sys.stderr,
        )
        return context
    return [*context, table_passage(query, result, options.today)]


def changed_search(
    options: argparse.Namespace, passages: list[Passage], allowed: set[int]
) -> list[tuple[int, float]]:
    """--change: the model changes the question, E5 searches what it
    wrote, and the reranker sorts the first RERANK_DEPTH passages by the
    customer's own question. Each result is (passage number, score)."""
    # Imported here, so a search by keywords never waits for PyTorch.
    from docqa.embed import MODEL, embed, embed_question, load_model
    from docqa.rewrite import search_texts, written_texts

    [written], _ = written_texts(
        options.documents, options.change, [options.question]
    )
    texts, as_passage = search_texts(
        options.change, options.question, written
    )
    for text in texts:
        print(f"searched: {' '.join(text.split())}", file=sys.stderr)
    model_name = options.model or MODEL
    model = load_model(model_name)
    vectors, parents = child_vectors(
        options.documents, passages, model, model_name
    )
    kept = [
        (vector, parent)
        for vector, parent in zip(vectors, parents, strict=True)
        if parent in allowed
    ]
    if as_passage:
        searched = embed(model, texts)
    else:
        searched = [embed_question(model, text) for text in texts]
    lists = [
        [
            number
            for number, _ in nearest_parents(
                vector,
                [child for child, _ in kept],
                [parent for _, parent in kept],
                k=RERANK_DEPTH,
            )
        ]
        for vector in searched
    ]
    # One list per search, merged by place. A single list stays as it is.
    found = [number for number, _ in fuse(lists)][:RERANK_DEPTH]
    return rerank(
        load_reranker(),
        options.question,
        [(number, passages[number - 1]) for number in found],
    )


def text_search(
    options: argparse.Namespace, passages: list[Passage], allowed: set[int]
) -> Callable[[str], list[tuple[int, float]]]:
    """One search for any text, the way --rerank searches: E5's first
    RERANK_DEPTH passages among the allowed ones, sorted by the reranker
    against that text. Each text searched goes to stderr."""
    # Imported here, so a search by keywords never waits for PyTorch.
    from docqa.embed import MODEL, embed_question, load_model

    model_name = options.model or MODEL
    model = load_model(model_name)
    vectors, parents = child_vectors(
        options.documents, passages, model, model_name
    )
    kept = [
        (vector, parent)
        for vector, parent in zip(vectors, parents, strict=True)
        if parent in allowed
    ]
    reranker = load_reranker()

    def search(text: str) -> list[tuple[int, float]]:
        print(f"searched: {' '.join(text.split())}", file=sys.stderr)
        found = nearest_parents(
            embed_question(model, text),
            [child for child, _ in kept],
            [parent for _, parent in kept],
            k=RERANK_DEPTH,
        )
        return rerank(
            reranker,
            text,
            [(number, passages[number - 1]) for number, _ in found],
        )

    return search


def several_search(
    options: argparse.Namespace, passages: list[Passage], allowed: set[int]
) -> list[tuple[int, float]]:
    """--decompose or --steps: several searches, each E5's first
    RERANK_DEPTH passages sorted by the reranker against its own text, and
    their lists taking turns. Each text searched goes to stderr. Each
    result is (passage number, score from the list whose turn took it)."""
    # Imported here, so a search by keywords never waits for PyTorch.
    from docqa.decompose import Writer, decomposed, multi_step

    search = text_search(options, passages, allowed)
    writer = Writer(options.documents)
    try:
        if options.decompose:
            _, taken = decomposed(writer, options.question, search)
        else:
            _, taken = multi_step(writer, options.question, search, passages)
    finally:
        writer.save()
    return taken


def tool_searched(
    options: argparse.Namespace, passages: list[Passage], allowed: set[int]
) -> Searched:
    """--tool: the model gets the search as a tool and decides whether,
    what and how often to search. ask without --local asks Claude through
    Anthropic's SDK; search, and ask --local, ask Qwen3 on this computer.
    When the model searched nothing, stderr says so."""
    # Imported here, so a search by keywords never waits for PyTorch.
    from docqa.tool import Chooser, claude_search, tool_search

    search = text_search(options, passages, allowed)
    if options.command == "ask" and not options.local:
        load_dotenv(find_dotenv(usecwd=True))
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            sys.exit(
                "docqa: ANTHROPIC_API_KEY is not set; put it in a .env "
                "file, or answer with --local"
            )
        searched = claude_search(
            anthropic_client(),
            options.question,
            search,
            passages,
            options.tool,
        )
    else:
        chooser = Chooser(options.documents)
        try:
            searched = tool_search(
                options.question,
                chooser.reply,
                search,
                passages,
                options.tool,
            )
        finally:
            chooser.save()
    if not searched.queries:
        print(
            "searched: nothing; the model answered at once", file=sys.stderr
        )
    return searched


def print_searches(options: argparse.Namespace) -> None:
    """Give Qwen3 the search as a tool for every question in each file,
    and print how often it searched: never, once, twice, or up to the
    limit. A file is a list of questions, each with a reader when it is
    not a customer; cases with passages, questions with no answer and
    messages that need no search all work."""
    from docqa.compare import allowed_by_reader, meaning_index
    from docqa.compare import reranked_search as search_for
    from docqa.rerank import load_reranker
    from docqa.tool import Chooser, tool_search

    files: list[tuple[Path, list[tuple[str, str]]]] = []
    for path in options.files:
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
            questions = [
                (item["question"], item.get("reader", "customer"))
                for item in items
            ]
        except OSError as error:
            sys.exit(f"docqa: cannot read {path}: {error.strerror}")
        except ValueError, KeyError, TypeError, AttributeError:
            sys.exit(f"docqa: {path} is not a list of questions")
        files.append((path, questions))
    passages = read_store(options.documents)
    allowed = allowed_by_reader(passages)
    for _, questions in files:
        for _, reader in questions:
            if reader not in allowed:
                sys.exit(f"docqa: no reader called {reader}")
    meaning = meaning_index(SETTINGS["rerank"], passages, options.documents)
    reranker = load_reranker()
    chooser = Chooser(options.documents)
    counts: list[tuple[str, list[int]]] = []
    try:
        for path, questions in files:
            searches = [0] * (MOST_SEARCHES + 1)
            for question, reader in questions:
                search = search_for(
                    meaning, reranker, passages, allowed[reader]
                )
                searched = tool_search(
                    question, chooser.reply, search, passages, options.tool
                )
                searches[len(searched.queries)] += 1
            counts.append((path.name, searches))
    finally:
        chooser.save()
    width = max(len("file"), *(len(name) for name, _ in counts)) + 2
    heads = ["none", "1", "2", *[str(n) for n in range(3, MOST_SEARCHES + 1)]]
    print(
        f"{'file':<{width}}{'questions':>9}  searches: "
        + "  ".join(f"{head:>4}" for head in heads)
    )
    for name, searches in counts:
        print(
            f"{name:<{width}}{sum(searches):>9}            "
            + "  ".join(f"{count:>4}" for count in searches)
        )
    print(
        f"start {options.tool}; at most {MOST_SEARCHES} searches a question"
    )


def read_questions(path: Path) -> list[Case]:
    """The questions in a cases' file, with their labels and patterns, or
    in a file of questions with no passages, such as no_answer.json."""
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        labelled = all("passages" in item for item in items)
    except OSError as error:
        sys.exit(f"docqa: cannot read {path}: {error.strerror}")
    except ValueError, TypeError:
        sys.exit(f"docqa: {path} is not a list of questions")
    try:
        return read_cases(path) if labelled else load_unanswerable(path)
    except KeyError, TypeError, AttributeError:
        sys.exit(f"docqa: {path} is not a list of questions")


@dataclass
class Answered:
    """One prompt's answers to one file's questions, in the order of its
    cases, with the passages each answer was given (empty for the tool
    loop, which reads its own)."""

    path: Path
    cases: list[Case]
    prompt: str
    answers: list[str]
    given: list[list[Passage]]
    # The reranker's score for the best passage of each question (0 for
    # the tool loop).
    best: list[float]


def answer_files(
    options: argparse.Namespace,
    names: list[str],
    reranker: CrossEncoder | None = None,
    models: list[str] | None = None,
) -> tuple[list[Answered], str]:
    """Answer every question in each file with each prompt named, from
    the three passages --rerank finds, and say which model answered. The
    reranker is loaded here when none is given. With --local, models
    names the model that answers with each prompt, in the same order;
    without it, Qwen3 1.7B answers with every prompt."""
    from docqa.answers import Answerer, build_messages, free_memory
    from docqa.compare import allowed_by_reader, meaning_index
    from docqa.compare import reranked_search as search_for
    from docqa.tool import Chooser, claude_search, tool_search

    files = [(path, read_questions(path)) for path in options.files]
    passages = read_store(options.documents)
    allowed = allowed_by_reader(passages)
    for _, cases in files:
        for case in cases:
            if case.reader not in allowed:
                sys.exit(f"docqa: no reader called {case.reader}")
    client: Anthropic | None = None
    if not options.local:
        load_dotenv(find_dotenv(usecwd=True))
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            sys.exit(
                "docqa: ANTHROPIC_API_KEY is not set; put it in a .env "
                "file, or answer with --local"
            )
        client = anthropic_client()
    meaning = meaning_index(SETTINGS["rerank"], passages, options.documents)
    reranker = reranker or load_reranker()
    answerer = Answerer(options.documents)
    chooser = Chooser(options.documents)
    models = models or [CHOOSER] * len(names)
    # Any other model answers through its own saved answers.
    others = {
        model: Answerer(options.documents, model)
        for model in set(models)
        if model != CHOOSER
    }

    def share_the_model() -> None:
        # Both answer with Qwen3. Two copies of it, beside E5 and the
        # reranker, do not fit in 16 GB and make the computer swap.
        answerer.generator = answerer.generator or chooser.generator
        chooser.generator = chooser.generator or answerer.generator

    def find(case: Case) -> tuple[list[Passage], float]:
        search = search_for(meaning, reranker, passages, allowed[case.reader])
        ranked = search(case.question)
        given = [passages[number - 1] for number, _ in ranked[:FOUND_TOP]]
        return given, ranked[0][1] if ranked else 0.0

    found: dict[int, tuple[list[Passage], float]] = {}
    if others and "tool" not in names:
        # Another model answers. Search for every question first, then let
        # go of E5 and the reranker: a model of 4 billion parameters
        # beside them does not fit in 16 GB and makes the computer swap.
        found = {id(case): find(case) for _, cases in files for case in cases}
        del meaning, reranker
        free_memory()

    def answer(
        name: str, model: str, case: Case
    ) -> tuple[str, list[Passage], float]:
        share_the_model()
        if name == "tool":
            search = search_for(
                meaning, reranker, passages, allowed[case.reader]
            )
            if client is not None:
                return (
                    claude_search(
                        client, case.question, search, passages, "first"
                    ).answer,
                    [],
                    0.0,
                )
            return (
                tool_search(
                    case.question, chooser.reply, search, passages, "first"
                ).answer,
                [],
                0.0,
            )
        given, best = found[id(case)] if found else find(case)
        system, message = build_messages(name, case.question, given)
        if client is not None:
            return ask_model(client, message, 1000, system), given, best
        tokens = QUOTE_TOKENS if name == "quotes-first" else LOCAL_TOKENS
        writer = others.get(model, answerer)
        return writer.answer(system, message, tokens), given, best

    results: list[Answered] = []
    try:
        for path, cases in files:
            for name, model in zip(names, models, strict=True):
                answered = [answer(name, model, case) for case in cases]
                if model in others:
                    others[model].unload()
                results.append(
                    Answered(
                        path,
                        cases,
                        name,
                        [text for text, _, _ in answered],
                        [given for _, given, _ in answered],
                        [best for _, _, best in answered],
                    )
                )
    finally:
        answerer.save()
        chooser.save()
        for other in others.values():
            other.save()
    if client is not None:
        return results, "Claude"
    return results, " and ".join(dict.fromkeys(models))


def print_answers(options: argparse.Namespace) -> None:
    """Answer every question in each file with each prompt, from the three
    passages --rerank finds, and print how many answers were right and
    how many said "I don't know"."""
    from docqa.answers import DECLINE, Counts, count

    results, model = answer_files(options, options.prompt or list(PROMPTS))
    rows: list[tuple[str, str, Counts]] = []
    for result in results:
        rows.append(
            (
                result.path.name,
                result.prompt,
                count(result.answers, result.cases),
            )
        )
        if options.answers:
            print(f"{result.path.name}, {result.prompt}:")
            for case, text in zip(result.cases, result.answers, strict=True):
                print(f"  {case.question}")
                # One line each: the answers' own line breaks would break
                # up the list.
                print(f"    {' '.join(text.split())}")
    width = max(len("file"), *(len(name) for name, _, _ in rows)) + 2
    prompt_width = max(len("prompt"), *(len(name) for _, name, _ in rows)) + 2
    print(
        f"{'file':<{width}}{'prompt':<{prompt_width}}questions  right  "
        f"{DECLINE}"
    )
    for file_name, name, counts in rows:
        right = "-" if counts.right is None else str(counts.right)
        print(
            f"{file_name:<{width}}{name:<{prompt_width}}"
            f"{counts.questions:>9}  {right:>5}  {counts.declined:>12}"
        )
    print(
        f"answered by {model} from the first {FOUND_TOP} passages"
        " --rerank finds"
    )


def read_gradings(path: Path) -> list[Grading]:
    """The gradings saved in a file, or none when there is no file yet."""
    from docqa.quality import load_gradings

    try:
        return load_gradings(path)
    except (ValueError, KeyError, TypeError) as error:
        sys.exit(f"docqa: {path} is not a file of gradings: {error}")


def typed(prompt: str) -> str:
    """A reply typed at the prompt. When the replies come from a pipe,
    each is printed after its prompt, so a log reads like the screen."""
    reply = input(prompt)
    if not sys.stdin.isatty():
        print(reply)
    return reply


def print_wrapped(text: str, indent: str, rest: str | None = None) -> None:
    """The text on lines that fit the screen, the first after the indent
    and the others after rest (the same indent when rest is None)."""
    print(
        textwrap.fill(
            " ".join(text.split()),
            width=76,
            initial_indent=indent,
            subsequent_indent=indent if rest is None else rest,
        )
    )


def grade_answers(options: argparse.Namespace) -> None:
    """Answer every question in the file with the prompt, from the three
    passages --rerank finds, and ask a person to grade each answer that
    has no grading yet: the question, its points, the passages sent and
    the answer, then the four criteria. A grading of an answer that has
    changed since is dropped. Each grading is saved as soon as it is
    made, so stopping keeps the work done."""
    from docqa.quality import current, grade_answer, save_gradings
    from docqa.review import sample

    results, model = answer_files(options, [options.prompt])
    result = results[0]
    chosen = list(range(len(result.cases)))
    if options.sample:
        chosen = sample(len(result.cases), options.sample, options.seed)
        print(
            f"a sample of {len(chosen)} of {len(result.cases)} answers, "
            f"seed {options.seed}"
        )
    for case in result.cases:
        if not case.points:
            sys.exit(
                f"docqa: no points for: {case.question}; write what a "
                "complete answer states before grading"
            )
    answered = list(zip(result.cases, result.answers, strict=True))
    gradings = read_gradings(options.grades)
    kept = [
        grading
        for grading in gradings
        if any(
            case.question == grading.question and text == grading.answer
            for case, text in answered
        )
    ]
    waiting = [
        (result.cases[number], result.answers[number], result.given[number])
        for number in chosen
        if not current(
            kept, result.cases[number].question, result.answers[number]
        )
    ]
    print(
        f"{len(waiting)} of {len(chosen)} answers to grade, "
        f"{len(gradings) - len(kept)} out-of-date gradings dropped"
    )
    for number, (case, text, given) in enumerate(waiting, start=1):
        print()
        print(f"{number} of {len(waiting)}: {case.question}")
        print("points:")
        for point in case.points:
            print_wrapped(point, "  - ")
        print("passages sent:")
        for place, passage in enumerate(given, start=1):
            print(f"  [{place}] {passage.source} > {passage.heading}")
            print_wrapped(passage.text, "      ")
        print("answer:")
        print_wrapped(text, "  ")
        kept.append(grade_answer(case.question, text, typed))
        save_gradings(options.grades, kept)
    print(f"answered by {model}; gradings in {options.grades}")


def print_agree(options: argparse.Namespace) -> None:
    """Put two graders' files side by side and print, for each criterion
    and all four, the four cells, how often they agree, how often they
    would by chance, and Cohen's kappa; with --differ, every answer they
    graded differently, with both grades and the notes."""
    from docqa.quality import NAMES
    from docqa.review import ALL_FOUR, pair_gradings, table

    first = read_gradings(options.first)
    second = read_gradings(options.second)
    paired, only_first, only_second = pair_gradings(first, second)
    if not paired:
        sys.exit("docqa: the two files grade no answer in common")
    print(
        f"answers both graded: {len(paired)} (only in the first file: "
        f"{only_first}, only in the second: {only_second})"
    )
    print()
    print(
        f"{'criterion':<11}both yes  both no  first yes  second yes"
        "  agree  chance  kappa"
    )
    for criterion in (*NAMES, ALL_FOUR):
        cells = table(paired, criterion)
        kappa = "-" if cells.kappa is None else f"{cells.kappa:.2f}"
        print(
            f"{criterion:<11}{cells.both_yes:>8}{cells.both_no:>9}"
            f"{cells.only_first_yes:>11}{cells.only_second_yes:>12}"
            f"{cells.agreement:>7.0%}{cells.chance:>8.0%}{kappa:>7}"
        )
    print("first yes, second yes: that grader alone said yes")
    if options.differ:
        print_differences(paired, ("first", "second"))


def print_differences(paired: list[Paired], names: tuple[str, str]) -> None:
    """Every answer two graders graded differently, criterion by
    criterion: the question, the answer, and each grade with its note,
    under the two graders' names."""
    from docqa.quality import NAMES
    from docqa.review import differences

    for criterion in NAMES:
        differ = differences(paired, criterion)
        if not differ:
            continue
        print()
        print(
            f"{criterion}: graded differently on {len(differ)} of "
            f"{len(paired)}"
        )
        for pair in differ:
            print(f"  {pair.first.question}")
            print_wrapped(pair.first.answer, "    answer: ", " " * 12)
            for who, grading in zip(
                names, (pair.first, pair.second), strict=True
            ):
                grade = "yes" if grading.grades[criterion] else "no"
                note = grading.notes.get(criterion, "")
                print_wrapped(
                    f"{who}: {grade}" + (f", {note}" if note else ""),
                    "    ",
                    " " * (len(who) + 6),
                )


def matched_gradings(
    result: Answered, gradings: list[Grading]
) -> list[tuple[Case, Grading, list[Passage]]]:
    """Each answer with the person's grading of it and the passages it
    was given; refused if any answer has no grading."""
    matched = []
    for case, text, given in zip(
        result.cases, result.answers, result.given, strict=True
    ):
        for grading in gradings:
            if grading.question == case.question and grading.answer == text:
                matched.append((case, grading, given))
                break
    missing = len(result.cases) - len(matched)
    if missing:
        sys.exit(
            f"docqa: {missing} answers have no grading; run docqa grade first"
        )
    return matched


def print_quality(options: argparse.Namespace) -> None:
    """Answer every question in the file with the prompt, as docqa grade
    does, and print, from the person's gradings: how many answers pass
    each criterion and all four, and how often the patterns check says
    the same as each criterion it could stand in for."""
    from docqa.quality import agreements, counts

    results, model = answer_files(options, [options.prompt])
    matched = matched_gradings(results[0], read_gradings(options.grades))
    graded = [grading for _, grading, _ in matched]
    cases = {case.question: case for case, _, _ in matched}
    total = len(graded)
    print(f"{'criterion':<12}passes")
    for name, passed in counts(graded).items():
        print(f"{name:<12}{passed:>2} of {total}")
    print()
    found = agreements(graded, cases)
    print(f"{'check':<11}{'against':<11}same  differ")
    for checked in found:
        print(
            f"{checked.check:<11}{checked.criterion:<11}"
            f"{checked.same:>4}  {len(checked.differ):>6}"
        )
    if options.differ:
        for checked in found:
            print()
            print(f"{checked.check} against {checked.criterion}:")
            for question, said in checked.differ:
                verdict = "passes" if said else "fails"
                print(f"  {checked.check} say {verdict}: {question}")
    print(f"answered by {model}; nothing in code checks faithful or relevant")


def hosted_asker(
    provider: str, instead: str = "judge without --hosted"
) -> Hosted:
    """How a hosted model is asked: the provider's SDK, with the key from
    the environment or a .env file. Stops when the key is not set, and
    says what to do instead."""
    refuse_hosted(provider)
    load_dotenv(find_dotenv(usecwd=True))
    if not has_key(provider):
        sys.exit(
            f"docqa: {KEYS[provider]} is not set; put it in a .env "
            f"file, or {instead}"
        )
    # Each SDK is imported only when its provider is asked.
    if provider == "google":
        return ask_google(google_client())
    if provider == "openai":
        return ask_openai(openai_client())
    return ask_anthropic(anthropic_client())


def judge_asker(
    options: argparse.Namespace,
) -> tuple[Callable[[str, str, int], str], str, Answerer | None]:
    """How the judge is asked: a function that sends a system prompt and
    a prompt with the most tokens the reply may take, the judge's name,
    and, for the local judge, where its replies are saved. --hosted asks
    the --provider's model, whose replies are not saved; --judge names
    another local judge."""
    # Not every command that asks the judge has these options.
    judge = getattr(options, "judge", None)
    provider = getattr(options, "provider", None)
    again = getattr(options, "again", None)
    if options.hosted and judge not in (None, JUDGE):
        sys.exit("docqa: --judge names a local judge; leave out --hosted")
    if provider and not options.hosted:
        sys.exit("docqa: --provider picks a hosted judge; add --hosted")
    if options.hosted and again is not None:
        sys.exit(
            "docqa: --again is for the local judge; a hosted judge's "
            "replies are not saved, so every run asks it again"
        )
    if options.hosted:
        provider = provider or "anthropic"
        asker = hosted_asker(provider)

        def ask_hosted(system: str, prompt: str, tokens: int) -> str:
            return asker(system, prompt, max(tokens, 1000))

        return ask_hosted, HOSTED[provider], None
    judge = judge or JUDGE
    replies = Answerer(options.documents, judge, again)

    def ask_local(system: str, prompt: str, tokens: int) -> str:
        return replies.answer(system, prompt, tokens)

    return ask_local, judge, replies


def print_judge(options: argparse.Namespace) -> None:
    """Answer every question as docqa grade does, have a model grade each
    answer in each style, and print, criterion by criterion, how often
    the judge says what the person said in the grades file."""
    from docqa.evaluate import labelled
    from docqa.judge import (
        JUDGE_TOKENS,
        Material,
        criteria_for,
        judge_answer,
        reason_for,
        scores_by_grade,
        tally,
    )

    results, model = answer_files(options, [options.prompt])
    matched = matched_gradings(results[0], read_gradings(options.grades))
    passages = read_store(options.documents)
    asker, judge_name, replies = judge_asker(options)

    def ask(system: str, prompt: str) -> str:
        return asker(system, prompt, JUDGE_TOKENS)

    gradings = [grading for _, grading, _ in matched]
    calls = 0
    for style in options.style:
        judged = []
        for case, grading, given in matched:
            material = Material(
                question=case.question,
                answer=grading.answer,
                sent=given,
                reference=labelled(passages, case),
                points=case.points,
            )
            judged.append(judge_answer(material, style, ask))
            calls += len(judged[-1])
            if replies:
                replies.save()
        found = [
            tally(name, gradings, judged) for name in criteria_for(style)
        ]
        print(f"style: {style}")
        print_table(
            [
                "criterion",
                "person",
                "judge",
                "same",
                "only judge yes",
                "only judge no",
                "no grade",
            ],
            [
                [
                    counted.criterion,
                    str(counted.person),
                    str(counted.judge),
                    str(counted.same),
                    str(len(counted.only_judge_yes)),
                    str(len(counted.only_judge_no)),
                    str(len(counted.no_grade)),
                ]
                for counted in found
            ],
        )
        if style == "scale":
            print()
            print_scale(gradings, judged, scores_by_grade)
        if options.save:
            save_judge_gradings(options.save, gradings, judged)
        if options.differ:
            replies_of = {
                grading.question: judgements
                for grading, judgements in zip(gradings, judged, strict=True)
            }
            for counted in found:
                for heading, questions in (
                    ("only the judge says yes", counted.only_judge_yes),
                    ("only the judge says no", counted.only_judge_no),
                    ("no grade", counted.no_grade),
                ):
                    if questions:
                        print(f"  {counted.criterion}, {heading}:")
                        for question in questions:
                            print(f"    {question}")
                            reason = reason_for(
                                replies_of[question], counted.criterion
                            )
                            if reason:
                                print(f"      judge: {reason}")
        print()
    new = replies.written if replies else 0
    print(
        f"judged by {judge_name} on the answers of {model}; "
        f"{calls} judgements, {new} new"
    )


def save_judge_gradings(
    path: Path, gradings: list[Grading], judged: list[list[Judgement]]
) -> None:
    """Write the judge's grades to a file of gradings, in the same form as
    a person's, and say how many answers it holds. An answer with a reply
    that had no grade is left out."""
    from docqa.judge import as_grading
    from docqa.quality import save_gradings

    kept = []
    for grading, judgements in zip(gradings, judged, strict=True):
        found = as_grading(grading.question, grading.answer, judgements)
        if found:
            kept.append(found)
    save_gradings(path, kept)
    print(
        f"the judge's grades: {path} ({len(kept)} answers, "
        f"{len(gradings) - len(kept)} left out: a reply had no grade)"
    )


def print_calibrate(options: argparse.Namespace) -> None:
    """Answer every question as docqa grade does, have the judge grade
    each labelled answer in one part, in one style, and print, criterion
    by criterion: the judge's kappa against the labels, the kappa two
    graders reach on the same answers, how many of the labels' failures
    the judge caught and of their passes it kept, and who should grade
    the criterion."""
    from docqa.calibrate import Calibration, part_of
    from docqa.cost import TokenTally, counting, tokenizer_count
    from docqa.evaluate import labelled
    from docqa.judge import JUDGE_TOKENS, Material, as_grading, judge_answer
    from docqa.quality import NAMES
    from docqa.review import ALL_FOUR, Paired, pair_gradings, table
    from docqa.versions import SHOWN, combined, save_versions

    # Before answering, which takes minutes: a judge the options refuse
    # stops the run at once.
    asker, judge_name, replies = judge_asker(options)
    results, model = answer_files(options, [options.prompt])
    result = results[0]
    labels = {
        (grading.question, grading.answer): grading
        for grading in read_gradings(options.grades)
    }
    chosen = part_of(len(result.cases), options.part, options.seed)
    passages = read_store(options.documents)

    def ask_judge(system: str, prompt: str) -> str:
        return asker(system, prompt, JUDGE_TOKENS)

    ask: Callable[[str, str], str] = ask_judge
    tally = TokenTally()
    # A local judge's own tokenizer, the one --judge names. A hosted model
    # counts its own way, so for --hosted DocQA's local judge counts: an
    # estimate of the bill, close but not exact.
    counted_with = judge_name if replies is not None else JUDGE
    if options.tokens:
        ask = counting(ask_judge, tokenizer_count(counted_with), tally)
    paired = []
    unlabelled = 0
    no_grade = 0
    calls = 0
    for number in chosen:
        case = result.cases[number]
        text = result.answers[number]
        label = labels.get((case.question, text))
        if label is None:
            unlabelled += 1
            continue
        material = Material(
            question=case.question,
            answer=text,
            sent=result.given[number],
            reference=labelled(passages, case),
            points=case.points,
        )
        judgements = judge_answer(material, options.style, ask)
        calls += len(judgements)
        if replies:
            replies.save()
        judged = as_grading(case.question, text, judgements)
        if judged is None:
            no_grade += 1
            continue
        paired.append(Paired(label, judged))
    seed = "" if options.part == "all" else f", seed {options.seed}"
    print(f"style: {options.style}")
    print(
        f"part {options.part}{seed}: {len(chosen)} of {len(result.cases)} "
        f"answers, {unlabelled} with no label, {no_grade} with no judge "
        "grade"
    )
    if not paired:
        sys.exit("docqa: no answer in this part has a label and a grade")
    graders: list[Paired] = []
    if options.graders:
        asked = {(pair.first.question, pair.first.answer) for pair in paired}
        first, second = (read_gradings(path) for path in options.graders)
        within = [
            grading
            for grading in first
            if (grading.question, grading.answer) in asked
        ]
        graders, _, _ = pair_gradings(within, second)
    print()
    heads = ["criterion", "kappa", "graders", "caught", "kept", "verdict"]
    if not graders:
        heads.remove("graders")
    rows = []
    scores: dict[str, dict[str, Any]] = {}
    for criterion in (*NAMES, ALL_FOUR):
        found = Calibration(
            criterion,
            table(paired, criterion),
            table(graders, criterion).kappa if graders else None,
        )
        verdict = ""
        if criterion != ALL_FOUR:
            trusted = found.trusted(options.min_kappa)
            verdict = "judge" if trusted else "by hand"
        scores[criterion] = {
            "kappa": found.cells.kappa,
            "caught": found.caught,
            "failures": found.failures,
            "kept": found.kept,
            "passes": found.passes,
            "verdict": verdict,
        }
        row = [
            criterion,
            show_kappa(found.cells.kappa),
            show_kappa(found.graders),
            f"{found.caught} of {found.failures}",
            f"{found.kept} of {found.passes}",
            verdict,
        ]
        if not graders:
            row.pop(2)
        rows.append(row)
    print_table(heads, rows)
    print(
        "caught: of the answers the labels fail, the judge failed too; "
        "kept: of those they pass, it passed too"
    )
    if graders:
        print("graders: kappa between the two graders, on the same answers")
    print(f"verdict: the judge grades it from a kappa of {options.min_kappa}")
    if options.differ:
        print_differences(paired, ("labels", "judge"))
    print()
    new = replies.written if replies else 0
    print(
        f"judged by {judge_name} on the answers of {model}; "
        f"{calls} judgements, {new} new"
    )
    if options.tokens:
        print(
            f"tokens: {tally.calls} calls, {tally.sent:,} sent, "
            f"{tally.received:,} got back, counted with {counted_with}'s "
            "tokenizer"
        )
    parts, settings = calibrate_parts(options)
    print(f"version: {combined(parts)[:SHOWN]}")
    if options.versions:
        save_versions(options.versions, parts, settings)
        print(f"versions: {options.versions} ({len(parts)} parts)")
    if options.runs:
        save_calibrate_run(options, parts, settings, scores, paired)


def save_calibrate_run(
    options: argparse.Namespace,
    parts: list[Part],
    settings: dict[str, Any],
    scores: dict[str, dict[str, Any]],
    paired: list[Paired],
) -> None:
    """Keep the calibrate run in the folder of runs, under the next
    number: the note, the time, the parts, the scores and every answer's
    grades from the labels and the judge."""
    from datetime import datetime

    from docqa.runs import Graded, Run, next_number, save_run

    run = Run(
        number=next_number(options.runs),
        when=datetime.now().astimezone().isoformat(timespec="seconds"),
        note=options.note,
        command="calibrate",
        parts=parts,
        settings=settings,
        scores=scores,
        answers=[
            Graded(
                pair.first.question,
                pair.first.answer,
                pair.first.grades,
                pair.second.grades,
            )
            for pair in paired
        ],
    )
    path = save_run(options.runs, run)
    print(f"run {run.number}: {path}")


def calibrate_parts(
    options: argparse.Namespace,
) -> tuple[list[Part], dict[str, Any]]:
    """Every part a docqa calibrate run depends on, with its fingerprint,
    and the settings' values."""
    import docqa
    from docqa.answers import prompt_words
    from docqa.judge import JUDGE_TOKENS, style_words
    from docqa.versions import (
        Part,
        code_part,
        file_fingerprint,
        files_fingerprint,
        model_part,
        model_revision,
        settings_fingerprint,
        text_fingerprint,
    )

    def local_model(role: str, name: str) -> Part:
        return model_part(role, name, model_revision(name))

    questions, labels = options.files[0], options.grades
    documents = readable_files(options.documents)
    # access.toml decides which passages a customer's search may return,
    # so it changes answers as much as a document does.
    access = options.documents / ACCESS_FILE
    if access.is_file():
        documents.append(access)
    settings: dict[str, Any] = {
        "part": options.part,
        "seed": options.seed,
        "min_kappa": options.min_kappa,
        "search": "rerank",
        "passages": FOUND_TOP,
        "answer_tokens": LOCAL_TOKENS,
        "judge_tokens": JUDGE_TOKENS,
    }
    # Only a run that asked the judge again has the setting, so a run
    # with the judge's likeliest replies keeps the settings it had.
    again = getattr(options, "again", None)
    if again is not None:
        settings["again"] = again
    parts = [
        Part(
            "questions", "data", file_fingerprint(questions), str(questions)
        ),
        Part("labels", "data", file_fingerprint(labels), str(labels)),
        Part(
            "documents",
            "data",
            files_fingerprint(documents, options.documents),
            f"{options.documents}: {len(documents)} files",
        ),
        Part(
            "answer prompt",
            "prompt",
            text_fingerprint(prompt_words(options.prompt)),
            options.prompt,
        ),
        Part(
            "judge prompt",
            "prompt",
            text_fingerprint(style_words(options.style)),
            options.style,
        ),
        local_model("answer model", CHOOSER)
        if options.local
        else model_part("answer model", HOSTED["anthropic"], None),
        model_part(
            "judge model", HOSTED[options.provider or "anthropic"], None
        )
        if options.hosted
        else local_model("judge model", options.judge or JUDGE),
        local_model("embedding model", SETTINGS["rerank"].model),
        local_model("reranker", RERANKER),
        Part(
            "settings",
            "setting",
            settings_fingerprint(settings),
            f"{len(settings)} values",
        ),
        code_part(Path(docqa.__file__).parent),
    ]
    return parts, settings


def print_parts(parts: list[Part]) -> None:
    """The table of parts: name, kind, the start of the fingerprint, and
    what was used."""
    from docqa.versions import SHOWN

    print_table(
        ["part", "kind", "fingerprint", "what"],
        [
            [part.name, part.kind, part.fingerprint[:SHOWN], part.what]
            for part in parts
        ],
        labels=4,
    )


def show_settings(settings: dict[str, Any]) -> str:
    """The settings on one line, name and value, in name order."""
    return ", ".join(f"{name} {settings[name]}" for name in sorted(settings))


def print_versions(options: argparse.Namespace) -> None:
    """One file of versions: its version, its parts and its settings. Two
    files: which parts differ, and which settings."""
    from docqa.versions import (
        SHOWN,
        changed_parts,
        changed_settings,
        combined,
        load_versions,
    )

    loaded = []
    for path in options.files:
        try:
            loaded.append(load_versions(path))
        except OSError as error:
            sys.exit(f"docqa: cannot read {path}: {error.strerror}")
        except ValueError, KeyError, TypeError:
            sys.exit(f"docqa: {path} is not a file of versions")
    if len(loaded) == 1:
        parts, settings = loaded[0]
        print(f"version: {combined(parts)[:SHOWN]}")
        print()
        print_parts(parts)
        print()
        print(f"settings: {show_settings(settings)}")
        return
    (first, first_settings), (second, second_settings) = loaded
    for label, path, parts in (
        ("first", options.files[0], first),
        ("second", options.files[1], second),
    ):
        print(f"{label + ':':7} {combined(parts)[:SHOWN]}  {path}")
    names = changed_parts(first, second)
    if not names:
        print("same version: no part differs")
        return
    print()
    kinds = {part.name: part.kind for part in [*second, *first]}
    before = {part.name: part.fingerprint[:SHOWN] for part in first}
    after = {part.name: part.fingerprint[:SHOWN] for part in second}
    print_table(
        ["part", "kind", "first", "second"],
        [
            [name, kinds[name], before.get(name, "-"), after.get(name, "-")]
            for name in names
        ],
        labels=4,
    )
    print(f"{len(names)} of {len(second)} parts differ")
    for name, old, new in changed_settings(first_settings, second_settings):
        print(f"setting {name}: {show_setting(old)} -> {show_setting(new)}")


def print_runs(options: argparse.Namespace) -> None:
    """No run number: every run in the folder, one line each. Two: the
    two runs side by side, part by part, score by score, and answer by
    answer."""
    from docqa.runs import load_run, load_runs, run_path

    try:
        if not options.numbers:
            runs = load_runs(options.folder)
        else:
            runs = [
                load_run(run_path(options.folder, number))
                for number in options.numbers
            ]
    except OSError as error:
        sys.exit(f"docqa: cannot read a run: {error.strerror}")
    except ValueError, KeyError, TypeError:
        sys.exit(f"docqa: {options.folder} holds a file that is not a run")
    if not options.numbers:
        print_run_list(options.folder, runs)
        return
    first, second = runs
    print_run_diff(first, second, options.criterion)


def print_run_list(folder: Path, runs: list[Run]) -> None:
    """One line per run: its number, when it was made, its version, its
    kappa on each criterion, and its note."""
    from docqa.versions import SHOWN

    if not runs:
        print(f"no runs in {folder}")
        return
    print_table(
        ["run", "when", "version", "note", *QUALITY_NAMES],
        [
            [
                str(run.number),
                run.when[:16].replace("T", " "),
                run.version[:SHOWN],
                run.note or "-",
                *(
                    show_kappa(run.scores[name]["kappa"])
                    for name in QUALITY_NAMES
                ),
            ]
            for run in runs
        ],
        labels=4,
    )
    print("kappa of the judge against the labels, per criterion")


def print_run_diff(first: Run, second: Run, criterion: str | None) -> None:
    """Two runs: their notes, which parts differ, the scores side by side
    with how many answers each criterion fixed and broke, how often a
    coin splits those that unevenly, the range the change is likely in,
    and the answers that moved, with their grades in each run."""
    from docqa.compare import sign_test
    from docqa.noise import DRAWS, interval
    from docqa.runs import fixed_and_broken, shared_answers
    from docqa.versions import SHOWN, changed_parts, changed_settings

    for label, run in (("first", first), ("second", second)):
        note = f"  {run.note}" if run.note else ""
        print(
            f"{label + ':':7} run {run.number}  {run.version[:SHOWN]}{note}"
        )
    names = changed_parts(first.parts, second.parts)
    if names:
        before = {part.name: part for part in first.parts}
        after = {part.name: part for part in second.parts}
        print()
        print_table(
            ["part", "kind", "first", "second"],
            [
                [
                    name,
                    (after.get(name) or before[name]).kind,
                    before[name].fingerprint[:SHOWN]
                    if name in before
                    else "-",
                    after[name].fingerprint[:SHOWN] if name in after else "-",
                ]
                for name in names
            ],
            labels=4,
        )
        print(f"{len(names)} of {len(second.parts)} parts differ")
        for name, old, new in changed_settings(
            first.settings, second.settings
        ):
            print(
                f"setting {name}: {show_setting(old)} -> {show_setting(new)}"
            )
    else:
        print("same version: no part differs")
    both, only_first, only_second = shared_answers(first, second)
    print()
    answers = "answer" if len(both) == 1 else "answers"
    print(
        f"{len(both)} {answers} in both runs, {only_first} only in the "
        f"first, {only_second} only in the second"
    )
    print()
    criteria = (*QUALITY_NAMES, ALL_FOUR)
    moved = {name: fixed_and_broken(both, name) for name in criteria}
    rows = []
    for name in criteria:
        before = first.scores[name]["kappa"]
        after = second.scores[name]["kappa"]
        # From the kappas as shown, so the change is what you read.
        change = (
            "-"
            if before is None or after is None
            else f"{round(after, 2) - round(before, 2):+.2f}"
        )
        fixed, broken = moved[name]
        likely = interval(both, name)
        rows.append(
            [
                name,
                show_kappa(before),
                show_kappa(after),
                change,
                str(len(fixed)),
                str(len(broken)),
                f"{sign_test(len(fixed), len(broken)):.3f}",
                "-"
                if likely is None
                else f"{likely[0]:+.2f} to {likely[1]:+.2f}",
            ]
        )
    print_table(
        [
            "criterion",
            "first",
            "second",
            "change",
            "fixed",
            "broken",
            "chance",
            "95% interval",
        ],
        rows,
    )
    print(
        "fixed: the judge and the labels disagreed in the first run and "
        "agree in the second; broken: the other way round"
    )
    print(
        "chance: how often a fair coin, one flip per moved answer, splits "
        "them at least this unevenly"
    )
    print(
        f"95% interval: the middle 95% of the change over {DRAWS} draws of "
        "the shared answers, with replacement"
    )
    for name in [criterion] if criterion else criteria:
        for heading, pairs in zip(
            ("fixed", "broken"), moved[name], strict=True
        ):
            if not pairs:
                continue
            print()
            print(f"{name}, {heading}: {len(pairs)}")
            for pair in pairs:
                print(f"  {pair.first.question}")
                print(f"    {moved_grades(pair, name)}")


def moved_grades(pair: Moved, criterion: str) -> str:
    """The labels' and the judge's grades on one answer in two runs, with
    an arrow where a grade changed."""
    from docqa.runs import passes

    def shown(first: dict[str, bool], second: dict[str, bool]) -> str:
        before, after = (
            "yes" if passes(grades, criterion) else "no"
            for grades in (first, second)
        )
        return before if before == after else f"{before} -> {after}"

    return (
        f"labels {shown(pair.first.labels, pair.second.labels)}, "
        f"judge {shown(pair.first.judge, pair.second.judge)}"
    )


def show_setting(value: object) -> str:
    """A setting's value, or - for a setting only one run has."""
    return "-" if value is None else str(value)


def show_kappa(kappa: float | None) -> str:
    """A kappa with two decimals, or - when there is none."""
    return "-" if kappa is None else f"{kappa:.2f}"


def print_faithful(options: argparse.Namespace) -> None:
    """Answer every question as docqa grade does, check each answer's
    claims one by one against the passages sent, and print how often
    that check, and the judge's one grade for the whole answer, say what
    the person said on faithful. Then the claims by verdict, and the two
    ways to sum them up: the mean share of supported claims, and the
    answers with a claim that is not supported."""
    from docqa.evaluate import labelled
    from docqa.faithful import (
        VERDICTS,
        check_answer,
        faithful,
        supported_share,
    )
    from docqa.judge import (
        JUDGE_TOKENS,
        SYSTEM,
        Judgement,
        Material,
        build_prompt,
        read_grade,
        read_reason,
        tally,
    )
    from docqa.quality import CRITERIA

    results, model = answer_files(options, [options.prompt])
    matched = matched_gradings(results[0], read_gradings(options.grades))
    passages = read_store(options.documents)
    ask, judge_name, replies = judge_asker(options)
    rubric = next(item for item in CRITERIA if item.name == "faithful")
    gradings = [grading for _, grading, _ in matched]
    whole: list[list[Judgement]] = []
    by_claim: list[list[Judgement]] = []
    checked_of = {}
    calls = 0
    for case, grading, given in matched:
        material = Material(
            question=case.question,
            answer=grading.answer,
            sent=given,
            reference=labelled(passages, case),
            points=case.points,
        )
        prompt = build_prompt(rubric, material, "examples")
        reply = ask(SYSTEM, prompt, JUDGE_TOKENS)
        whole.append([Judgement("faithful", reply, read_grade(reply))])
        checked = check_answer(case.question, grading.answer, given, ask)
        checked_of[case.question] = checked
        replies_text = "\n".join(claim.reply for claim in checked)
        by_claim.append(
            [Judgement("faithful", replies_text, faithful(checked))]
        )
        calls += 2 + len(checked)
        if replies:
            replies.save()
    found = [
        ("whole answer", tally("faithful", gradings, whole)),
        ("claim by claim", tally("faithful", gradings, by_claim)),
    ]
    print_table(
        [
            "faithful",
            "person",
            "judge",
            "same",
            "only judge yes",
            "only judge no",
            "no grade",
        ],
        [
            [
                label,
                str(counted.person),
                str(counted.judge),
                str(counted.same),
                str(len(counted.only_judge_yes)),
                str(len(counted.only_judge_no)),
                str(len(counted.no_grade)),
            ]
            for label, counted in found
        ],
    )
    every = [claim for checked in checked_of.values() for claim in checked]
    print()
    print_table(
        ["claims", *VERDICTS, "no verdict"],
        [
            [
                str(len(every)),
                *(
                    str(sum(claim.verdict == verdict for claim in every))
                    for verdict in VERDICTS
                ),
                str(sum(claim.verdict is None for claim in every)),
            ]
        ],
    )
    shares = [
        share
        for share in map(supported_share, checked_of.values())
        if share is not None
    ]
    failing = sum(
        faithful(checked) is False for checked in checked_of.values()
    )
    print()
    print(
        f"mean share of supported claims: {sum(shares) / len(shares):.2f}"
        f" over {len(shares)} answers with claims"
    )
    print(f"answers with a claim not supported: {failing} of {len(matched)}")
    if options.differ:
        counted = found[1][1]
        for heading, questions in (
            ("only the judge says yes", counted.only_judge_yes),
            ("only the judge says no", counted.only_judge_no),
            ("no verdict", counted.no_grade),
        ):
            if not questions:
                continue
            print()
            print(f"claim by claim, {heading}:")
            for question in questions:
                print(f"  {question}")
                for claim in checked_of[question]:
                    print(f"    {claim.verdict}: {claim.claim}")
                    if claim.verdict != "supported":
                        reason = read_reason(claim.reply)
                        print(f"      checker: {reason}")
    print()
    new = replies.written if replies else 0
    print(
        f"checked by {judge_name} on the answers of {model}; "
        f"{calls} calls, {new} new"
    )


def print_abstain(options: argparse.Namespace) -> None:
    """Answer every question in the files with the prompt, from the
    three passages --rerank finds, have a model read whether each answer
    answers, answers part or declines, and print the answers by what
    DocQA should have done and what each did, the outcomes, and how
    often the exact words "I don't know" say what the judge says."""
    from docqa.abstain import (
        BEHAVIOURS,
        DECLINE,
        RIGHT,
        WRONG,
        judge_abstention,
        table,
    )
    from docqa.answers import declined

    results, model = answer_files(options, [options.prompt])
    ask, judge_name, replies = judge_asker(options)
    judged: list[Abstention] = []
    for result in results:
        for case, answer, given in zip(
            result.cases, result.answers, result.given, strict=True
        ):
            judged.append(judge_abstention(case, answer, given, ask))
            if replies:
                replies.save()
    counts = table(judged)
    print_table(
        ["should", *BEHAVIOURS, "no stance"],
        [
            [should, *(str(count) for count in counts[should].values())]
            for should in BEHAVIOURS
        ],
    )
    outcomes = [item.outcome for item in judged]
    print()
    for label, names in (("right", RIGHT), ("wrong", WRONG)):
        found = ", ".join(f"{name} {outcomes.count(name)}" for name in names)
        print(f"{label}: {found}")
    words = [declined(item.answer) for item in judged]
    judge = [item.stance == DECLINE for item in judged]
    same = sum(said == read for said, read in zip(words, judge, strict=True))
    print(
        f'"I don\'t know" in the exact words and the judge\'s "decline": '
        f"same on {same} of {len(judged)}"
    )
    if options.differ:
        for name in (*WRONG, None):
            listed = [item for item in judged if item.outcome == name]
            if not listed:
                continue
            print()
            print(f"{name or 'no stance'}:")
            for item in listed:
                print_abstention(item)
        differ = [
            item
            for item, said, read in zip(judged, words, judge, strict=True)
            if said != read
        ]
        if differ:
            print()
            print("the exact words and the judge differ:")
            for item in differ:
                print_abstention(item)
    print()
    new = replies.written if replies else 0
    print(
        f"judged by {judge_name} on the answers of {model}; "
        f"{len(judged)} calls, {new} new"
    )


def print_abstention(item: Abstention) -> None:
    """One answer under --differ: its question, what it should have done
    and what it did, the answer, and the judge's reason."""
    from docqa.judge import read_reason

    print(f"  {item.question}")
    print(f"    should {item.expected}, did {item.stance or '?'}")
    print(f"    answer: {' '.join(item.answer.split())}")
    print(f"    judge: {read_reason(item.reply)}")


def side_name(prompt: str, model: str, padded: bool) -> str:
    """How the output names one side of the pairs: its prompt, the model
    that answered when it is not Qwen3 1.7B, and "padded" for answers
    with PADDING around them."""
    name = prompt
    if model != CHOOSER:
        name += f" ({model.split('/')[-1]})"
    return f"{name}, padded" if padded else name


def print_pairwise(options: argparse.Namespace) -> None:
    """Answer every question in the files with the old and the new
    prompt, from the same three passages, have a model pick the better
    answer of each pair, and print how many pairs each prompt won. With
    --both-orders, judge every pair a second time with the answers
    swapped, and print how the picks moved. With --preferences, also
    print how often the judge picked as the saved preferences do."""
    from docqa.pairwise import (
        FLIPPED,
        NEW,
        OLD,
        SAME,
        TIE,
        agreement,
        compare_answers,
        compare_both_orders,
        letters,
        load_preferences,
        pad,
        tally,
        tally_both,
        win_rate,
    )

    old_model = options.old_model or CHOOSER
    new_model = options.new_model or CHOOSER
    same_side = (options.old, old_model) == (options.new, new_model)
    if same_side and not options.pad:
        sys.exit("docqa: --old and --new name the same prompt")
    if not options.local and (options.old_model or options.new_model):
        sys.exit("docqa: --old-model and --new-model need --local")
    preferences = []
    if options.preferences:
        try:
            preferences = load_preferences(options.preferences)
        except OSError as error:
            sys.exit(
                f"docqa: cannot read {options.preferences}: {error.strerror}"
            )
        except (ValueError, KeyError, TypeError) as error:
            sys.exit(f"docqa: {options.preferences}: {error}")
    results, model = answer_files(
        options, [options.old, options.new], models=[old_model, new_model]
    )
    old_name = side_name(options.old, old_model, False)
    new_name = side_name(options.new, new_model, options.pad)
    ask, judge_name, replies = judge_asker(options)
    compare = compare_both_orders if options.both_orders else compare_answers
    compared: list[Comparison | BothOrders] = []
    for old, new in zip(results[::2], results[1::2], strict=True):
        for case, old_answer, new_answer, given in zip(
            old.cases, old.answers, new.answers, old.given, strict=True
        ):
            if options.pad:
                new_answer = pad(new_answer)
            compared.append(
                compare(case.question, old_answer, new_answer, given, ask)
            )
            if replies:
                replies.save()
    pairs = [item for item in compared if isinstance(item, BothOrders)]
    once = [item for item in compared if isinstance(item, Comparison)]
    counts = tally_both(pairs) if options.both_orders else tally(once)
    headings = ["", "new better", "old better", "tie"]
    if options.both_orders:
        headings.append("flipped")
    print_table(
        [*headings, "same answer", "no pick"],
        [["pairs", *(str(count) for count in counts.values())]],
    )
    print()
    rate = win_rate(counts)
    if rate is None:
        print("neither side won a pair")
    else:
        decided = counts[NEW] + counts[OLD]
        print(
            f"{new_name} wins {rate:.0%} of the pairs one side won "
            f"({counts[NEW]} of {decided}) against {old_name}"
        )
    if options.both_orders:
        cells = letters(pairs)
        print()
        print_table(
            ["old as A / new as A", "A", "B", "tie", "no pick"],
            [
                [row, *(str(count) for count in found.values())]
                for row, found in cells.items()
            ],
        )
        place = cells["A"]["A"] + cells["B"]["B"]
        judged = sum(sum(found.values()) for found in cells.values())
        print(
            f"picked the same place both times: {place} of {judged} pairs "
            f"(A both times {cells['A']['A']}, B both times "
            f"{cells['B']['B']})"
        )
    if preferences:
        columns = (NEW, OLD, TIE, FLIPPED) if options.both_orders else None
        found_cells = agreement(compared, preferences, columns)
        print()
        print_table(
            [
                "preferences",
                *(f"judge {column}" for column in columns or (NEW, OLD, TIE)),
                "no pick",
            ],
            [
                [saved, *(str(count) for count in row.values())]
                for saved, row in found_cells.items()
            ],
        )
        labelled = sum(sum(row.values()) for row in found_cells.values())
        same = sum(found_cells[side][side] for side in (NEW, OLD, TIE))
        print(
            f"the judge and the preferences: same on {same} of "
            f"{labelled} pairs"
        )
    if options.differ:
        for winner in (NEW, OLD, TIE, FLIPPED, None):
            listed = [item for item in compared if item.winner == winner]
            if not listed:
                continue
            print()
            print(f"{winner or 'no pick'}:")
            for item in listed:
                print_comparison(item)
    print()
    calls = sum(
        (2 if options.both_orders else 1)
        for item in compared
        if item.winner != SAME
    )
    new_calls = replies.written if replies else 0
    if (old_name, new_name) != (options.old, options.new):
        print(f"old: {old_name}; new: {new_name}")
    print(
        f"judged by {judge_name} on the answers of {model}; "
        f"{calls} calls, {new_calls} new"
    )


def print_comparison(item: Comparison | BothOrders) -> None:
    """One pair under --differ: its question, both answers, and the
    judge's reason; for a pair judged in both orders, the pick and the
    reason of each order."""
    from docqa.judge import read_reason

    print(f"  {item.question}")
    if isinstance(item, BothOrders):
        print(f"    old: {' '.join(item.old.split())}")
        print(f"    new: {' '.join(item.new.split())}")
        for label, judged in (
            ("old as A", item.old_first),
            ("new as A", item.new_first),
        ):
            print(
                f"    {label}, picked {judged.pick or 'nothing'}: "
                f"{read_reason(judged.reply)}"
            )
        return
    print(f"    old (A): {' '.join(item.old.split())}")
    print(f"    new (B): {' '.join(item.new.split())}")
    print(f"    judge: {read_reason(item.reply)}")


def print_scale(
    gradings: list[Grading],
    judged: list[list[Judgement]],
    scores_by_grade: Callable[
        [str, list[Grading], list[list[Judgement]]], dict[bool, list[int]]
    ],
) -> None:
    """For the scale: how many answers got each score, apart for the
    answers the person passed and failed, then how often the judge and
    the person agree for each score an answer could pass from."""
    from docqa.judge import tally
    from docqa.quality import NAMES

    rows = []
    for name in NAMES:
        found = scores_by_grade(name, gradings, judged)
        for passed, label in ((True, "person yes"), (False, "person no")):
            rows.append(
                [
                    f"{name}, {label}",
                    *(
                        str(found[passed].count(score))
                        for score in range(1, 6)
                    ),
                ]
            )
    print_table(["scores given", "1", "2", "3", "4", "5"], rows)
    print()
    agree = []
    for name in NAMES:
        cells = []
        for lowest in range(2, 6):
            moved = [
                [
                    Judgement(
                        judgement.criterion,
                        judgement.reply,
                        None
                        if judgement.score is None
                        else judgement.score >= lowest,
                        judgement.score,
                    )
                    for judgement in judgements
                ]
                for judgements in judged
            ]
            cells.append(str(tally(name, gradings, moved).same))
        agree.append([name, *cells])
    print_table(["same, passing from", "2", "3", "4", "5"], agree)


def print_citations(options: argparse.Namespace) -> None:
    """Answer every question in each file with each prompt, check every
    claim's citations against the passages the answer was given, and
    print a table per file, a column per prompt: how many claims got
    each verdict, then the answers on both sides, right and "I don't
    know", before and after the check."""
    from docqa.answers import declined
    from docqa.citations import VERDICTS, check_answer, claim_text

    results, model = answer_files(options, options.prompt or ["quotes"])
    columns: dict[str, dict[str, list[str]]] = {}
    for result in results:
        tally = dict.fromkeys(VERDICTS, 0)
        if options.claims:
            print(f"{result.path.name}, {result.prompt}:")
        shown = []
        for case, text, given in zip(
            result.cases, result.answers, result.given, strict=True
        ):
            checked = check_answer(text, given)
            shown.append(checked.shown)
            for _, found in checked.claims:
                tally[found.said] += 1
            if options.claims and checked.claims:
                print(f"  {case.question}")
                for claim, found in checked.claims:
                    print(f"    {found.said}: {claim_text(claim)}")
                    if found.words:
                        print(f"      [{found.number}] {found.words}")
        columns.setdefault(result.path.name, {})[result.prompt] = [
            str(sum(tally.values())),
            *(str(count) for count in tally.values()),
            str(len(result.cases)),
            right_count(result.answers, result.cases),
            right_count(shown, result.cases),
            str(sum(declined(text) for text in result.answers)),
            str(sum(declined(text) for text in shown)),
        ]
    labels = [
        "claims",
        *(f"  {said}" for said in VERDICTS),
        "questions",
        "right",
        "right after the check",
        "I don't know",
        "I don't know after the check",
    ]
    for name, by_prompt in columns.items():
        rows = [
            [label, *(column[place] for column in by_prompt.values())]
            for place, label in enumerate(labels)
        ]
        print_table([name, *by_prompt], rows)
        print()
    print(
        f"answered by {model} from the first {FOUND_TOP} passages"
        " --rerank finds"
    )


def print_declines(options: argparse.Namespace) -> None:
    """Answer every question in each file as ask --rerank does, and as
    ask --rerank --check does, give each answer the reply --decline
    gives, and print a table per file: how many replies of each kind,
    then the right and "I don't know" answers before and after."""
    from docqa.answers import declined
    from docqa.citations import check_answer
    from docqa.declines import KINDS, reply

    reranker = load_reranker()
    score = scores_of(reranker)
    results, model = answer_files(options, ["docqa", "quotes"], reranker)
    columns: dict[str, dict[str, list[str]]] = {}
    for result in results:
        checked = result.prompt == "quotes"
        name = "ask --check" if checked else "ask"
        before = [
            check_answer(text, given).shown if checked else text
            for text, given in zip(result.answers, result.given, strict=True)
        ]
        replies = [
            reply(case.question, text, best, given, score)
            for case, text, best, given in zip(
                result.cases, before, result.best, result.given, strict=True
            )
        ]
        if options.replies:
            print(f"{result.path.name}, {name}:")
            for case, replied in zip(result.cases, replies, strict=True):
                print(f"  {case.question}")
                print(f"    {replied.kind}: {' '.join(replied.text.split())}")
        now = [replied.text for replied in replies]
        columns.setdefault(result.path.name, {})[name] = [
            str(len(result.cases)),
            *(
                str(sum(replied.kind == kind for replied in replies))
                for kind in KINDS
            ),
            right_count(before, result.cases),
            right_count(now, result.cases),
            str(sum(declined(text) for text in before)),
            str(sum(declined(text) for text in now)),
        ]
    labels = [
        "questions",
        *(f"  {kind}" for kind in KINDS),
        "right before",
        "right with --decline",
        "I don't know before",
        "I don't know with --decline",
    ]
    for file_name, by_setting in columns.items():
        rows = [
            [label, *(column[place] for column in by_setting.values())]
            for place, label in enumerate(labels)
        ]
        print_table([file_name, *by_setting], rows)
        print()
    print(
        f"answered by {model} from the first {FOUND_TOP} passages"
        f" --rerank finds; no model needed under {FLOOR:g}"
    )


def arranged(
    options: argparse.Namespace,
    passages: list[Passage],
    found: list[tuple[int, str]],
    reranker: CrossEncoder | None,
) -> list[Passage]:
    """The passages ask gives the model: the ones found, compressed with
    --compress, in the order --order names."""
    context = [passages[number - 1] for number, _ in found]
    if options.compress and reranker is not None:
        context = compress(options.question, context, scores_of(reranker))
    return in_order(context, ORDERS[options.order])


def print_layouts(options: argparse.Namespace) -> None:
    """Answer every question in each file under every layout of LAYOUTS,
    with DocQA's prompt, and print a table per file, a row per layout:
    the prompt's tokens, a question on average; the right answers, and
    how many questions are right where DocQA's own layout was wrong and
    wrong where it was right, with the chance of that split; and the "I
    don't know" answers."""
    from docqa.answers import Answerer, build_messages, declined
    from docqa.arrange import laid_out, token_counter
    from docqa.compare import allowed_by_reader, meaning_index
    from docqa.compare import reranked_search as search_for

    files = [(path, read_questions(path)) for path in options.files]
    passages = read_store(options.documents)
    allowed = allowed_by_reader(passages)
    for _, cases in files:
        for case in cases:
            if case.reader not in allowed:
                sys.exit(f"docqa: no reader called {case.reader}")
    client: Anthropic | None = None
    if not options.local:
        load_dotenv(find_dotenv(usecwd=True))
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            sys.exit(
                "docqa: ANTHROPIC_API_KEY is not set; put it in a .env "
                "file, or answer with --local"
            )
        client = anthropic_client()
    meaning = meaning_index(SETTINGS["rerank"], passages, options.documents)
    reranker = load_reranker()
    score = scores_of(reranker)
    answerer = Answerer(options.documents)
    count_tokens = token_counter()
    try:
        for path, cases in files:
            # The reranker's whole list, once a question: every layout
            # takes its passages from it.
            ranked = [
                [
                    passages[number - 1]
                    for number, _ in search_for(
                        meaning, reranker, passages, allowed[case.reader]
                    )(case.question)
                ]
                for case in cases
            ]
            checked = all(case.must for case in cases)
            first: list[bool] = []
            rows = []
            for layout in LAYOUTS:
                texts = []
                tokens = 0
                for case, found in zip(cases, ranked, strict=True):
                    given = laid_out(case.question, found, layout, score)
                    system, message = build_messages(
                        "docqa", case.question, given
                    )
                    tokens += count_tokens(message)
                    if client is not None:
                        texts.append(ask_model(client, message, 1000, system))
                    else:
                        texts.append(answerer.answer(system, message))
                if options.answers:
                    print(f"{path.name}, {layout.name}:")
                    for case, text in zip(cases, texts, strict=True):
                        print(f"  {case.question}")
                        print(f"    {' '.join(text.split())}")
                good = [
                    checked and right(text, case)
                    for text, case in zip(texts, cases, strict=True)
                ]
                first = first or good
                pairs = list(zip(first, good, strict=True))
                better = sum(new and not old for old, new in pairs)
                worse = sum(old and not new for old, new in pairs)
                rows.append(
                    [
                        layout.name,
                        str(round(tokens / len(cases))),
                        str(sum(good)) if checked else "-",
                        str(better) if checked else "-",
                        str(worse) if checked else "-",
                        f"{sign_test(better, worse):.2f}" if checked else "-",
                        str(sum(declined(text) for text in texts)),
                    ]
                )
            # DocQA's own layout is the one the others are compared with.
            rows[0][3:6] = ["-", "-", "-"]
            heads = [path.name, "tokens", "right", "better", "worse"]
            print_table([*heads, "chance", "I don't know"], rows)
            print()
    finally:
        answerer.save()
    model = "Claude" if client is not None else CHOOSER
    print(f"answered by {model} from the passages --rerank finds")
    print(
        f"better and worse than {LAYOUTS[0].name}; tokens by "
        f"{LOCAL_MODEL}'s tokenizer"
    )


def print_clash(clash: Clash, passages: list[Passage]) -> None:
    """Two sentences that contradict each other, the older one first,
    each with its file and date, and what DocQA does about them."""
    older = passages[clash.older]
    newer = passages[clash.newer]
    action = (
        "the older passage dropped"
        if clash.dated
        else "no date to choose by, both kept"
    )
    print(f"Clash {clash.score:.3f}, {action}:")
    for label, passage, words in (
        ("older", older, clash.old_words),
        ("newer", newer, clash.new_words),
    ):
        date = passage.meta.date or "no date"
        print(f"  {label}  {passage.source}, {date}: {words}")


def newest_found(
    question: str,
    passages: list[Passage],
    reranked: list[tuple[int, float]],
    reranker: CrossEncoder,
) -> list[tuple[int, float]]:
    """The reranker's list without the older passage of each dated clash
    among its first DEPTH; each clash is printed first."""
    from docqa.conflicts import (
        clashes,
        contradictions_of,
        load_nli,
        newest,
    )

    checked = [passages[number - 1] for number, _ in reranked[:DEPTH]]
    found = clashes(
        question,
        checked,
        scores_of(reranker),
        contradictions_of(load_nli()),
    )
    for clash in found:
        print_clash(clash, checked)
    if found:
        print()
    # The places of found are places in checked, the first DEPTH of
    # reranked: the rest of the list stays as it is.
    return newest(reranked[:DEPTH], found) + reranked[DEPTH:]


def print_conflicts(options: argparse.Namespace) -> None:
    """Answer every question in each file three ways and print a table
    per file, a row each: ask as it is, with DocQA's prompt and the
    first 3 passages --rerank finds; the same without the rule on dates
    or the dates; and ask --newest. Each row counts the right answers,
    the answers an out-of-date page gave, the questions right where ask
    was wrong and wrong where it was right, with the chance of that
    split, and the "I don't know" answers."""
    from docqa.answers import Answerer, build_messages, declined
    from docqa.compare import allowed_by_reader, meaning_index
    from docqa.compare import reranked_search as search_for
    from docqa.conflicts import (
        clashes,
        contradictions_of,
        load_nli,
        newest,
        undated_message,
    )
    from docqa.evaluate import outdated

    files = [(path, read_questions(path)) for path in options.files]
    passages = read_store(options.documents)
    allowed = allowed_by_reader(passages)
    for _, cases in files:
        for case in cases:
            if case.reader not in allowed:
                sys.exit(f"docqa: no reader called {case.reader}")
    client: Anthropic | None = None
    if not options.local:
        load_dotenv(find_dotenv(usecwd=True))
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            sys.exit(
                "docqa: ANTHROPIC_API_KEY is not set; put it in a .env "
                "file, or answer with --local"
            )
        client = anthropic_client()
    meaning = meaning_index(SETTINGS["rerank"], passages, options.documents)
    reranker = load_reranker()
    score = scores_of(reranker)
    contradicts = contradictions_of(load_nli())
    answerer = Answerer(options.documents)
    names = ["ask", "no dates", "ask --newest"]
    try:
        for path, cases in files:
            messages: dict[str, list[tuple[str, str]]] = {
                name: [] for name in names
            }
            disagree = 0
            for case in cases:
                checked = [
                    passages[number - 1]
                    for number, _ in search_for(
                        meaning, reranker, passages, allowed[case.reader]
                    )(case.question)[:DEPTH]
                ]
                found = clashes(case.question, checked, score, contradicts)
                disagree += bool(found)
                if options.clashes and found:
                    print(f"{path.name}: {case.question}")
                    for clash in found:
                        print_clash(clash, checked)
                    print()
                first = checked[:FOUND_TOP]
                kept = newest(checked, found)[:FOUND_TOP]
                messages["ask"].append(
                    build_messages("docqa", case.question, first)
                )
                messages["no dates"].append(
                    ("", undated_message(case.question, first))
                )
                messages["ask --newest"].append(
                    build_messages("docqa", case.question, kept)
                )
            checked_right = all(case.must for case in cases)
            checked_old = any(case.old for case in cases)
            baseline: list[bool] = []
            rows = []
            for name in names:
                texts = [
                    ask_model(client, message, 1000, system)
                    if client is not None
                    else answerer.answer(system, message)
                    for system, message in messages[name]
                ]
                if options.answers:
                    print(f"{path.name}, {name}:")
                    for case, text in zip(cases, texts, strict=True):
                        print(f"  {case.question}")
                        print(f"    {' '.join(text.split())}")
                pairs = list(zip(texts, cases, strict=True))
                good = [
                    checked_right and right(text, case)
                    for text, case in pairs
                ]
                baseline = baseline or good
                compared = list(zip(baseline, good, strict=True))
                better = sum(new and not old for old, new in compared)
                worse = sum(old and not new for old, new in compared)
                old_count = sum(outdated(text, case) for text, case in pairs)
                rows.append(
                    [
                        name,
                        str(sum(good)) if checked_right else "-",
                        str(old_count) if checked_old else "-",
                        str(better) if checked_right else "-",
                        str(worse) if checked_right else "-",
                        (
                            f"{sign_test(better, worse):.2f}"
                            if checked_right
                            else "-"
                        ),
                        str(sum(declined(text) for text in texts)),
                    ]
                )
            # Ask as it is is the row the others are compared with.
            rows[0][3:6] = ["-", "-", "-"]
            heads = [path.name, "right", "old", "better", "worse"]
            print_table([*heads, "chance", "I don't know"], rows)
            print(
                f"{disagree} of {len(cases)} questions: passages that "
                f"disagree in the first {DEPTH}"
            )
            print()
    finally:
        answerer.save()
    model = "Claude" if client is not None else CHOOSER
    print(f"answered by {model} from the passages --rerank finds")
    print(f"better and worse than ask; clashes by {NLI} at {CLASH:g} or more")


def print_followups(options: argparse.Namespace) -> None:
    """Search and answer every case of each file three ways, and print a
    table per kind of case, a row each: the question alone, as typed;
    the customer's earlier questions joined to it; and the standalone
    question the model wrote from the conversation. Each row counts the
    cases whose labelled passage is in the first 3, the right answers,
    the cases right where the question alone was wrong and wrong where it
    was right, with the chance of that split, and the "I don't know"
    answers."""
    from docqa.answers import Answerer, build_messages, declined
    from docqa.compare import allowed_by_reader, meaning_index
    from docqa.compare import reranked_search as search_for
    from docqa.followup import joined, standalone_questions

    files = [(path, read_cases(path)) for path in options.files]
    passages = read_store(options.documents)
    allowed = allowed_by_reader(passages)
    for path, cases in files:
        for case in cases:
            if case.reader not in allowed:
                sys.exit(f"docqa: no reader called {case.reader}")
            if not case.must:
                sys.exit(f"docqa: a case in {path} has no patterns")
    client: Anthropic | None = None
    if not options.local:
        load_dotenv(find_dotenv(usecwd=True))
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            sys.exit(
                "docqa: ANTHROPIC_API_KEY is not set; put it in a .env "
                "file, or answer with --local"
            )
        client = anthropic_client()
    meaning = meaning_index(SETTINGS["rerank"], passages, options.documents)
    reranker = load_reranker()
    answerer = Answerer(options.documents)
    names = ["alone", "joined", "standalone"]
    written = 0
    try:
        for path, cases in files:
            rewritten, count = standalone_questions(
                options.documents,
                [(case.history, case.question) for case in cases],
            )
            written += count
            texts = {
                "alone": [case.question for case in cases],
                "joined": [
                    joined(case.history, case.question) for case in cases
                ],
                "standalone": rewritten,
            }
            if options.questions:
                print(f"{path.name}:")
                for index, case in enumerate(cases):
                    print(f"  {case.question}")
                    for name in names[1:]:
                        text = " / ".join(texts[name][index].splitlines())
                        print(f"    {name}: {text}")
                print()
            kinds = list(dict.fromkeys(case.kind for case in cases))
            results: dict[str, list[tuple[bool, bool, bool]]] = {}
            for name in names:
                results[name] = []
                for case, text in zip(cases, texts[name], strict=True):
                    # Both E5 and the reranker read the same text: the
                    # follow-up alone is not the customer's whole question.
                    found = [
                        passages[number - 1]
                        for number, _ in search_for(
                            meaning, reranker, passages, allowed[case.reader]
                        )(text)[:FOUND_TOP]
                    ]
                    system, message = build_messages("docqa", text, found)
                    answer = (
                        ask_model(client, message, 1000, system)
                        if client is not None
                        else answerer.answer(system, message)
                    )
                    if options.answers:
                        print(f"{path.name}, {name}: {case.question}")
                        print(f"    {' '.join(answer.split())}")
                    results[name].append(
                        (
                            search_found(case, found),
                            right(answer, case),
                            declined(answer),
                        )
                    )
            if options.answers:
                print()
            for kind in kinds:
                places = [
                    index
                    for index, case in enumerate(cases)
                    if case.kind == kind
                ]
                baseline = [results["alone"][index][1] for index in places]
                rows = []
                for name in names:
                    picked = [results[name][index] for index in places]
                    good = [is_right for _, is_right, _ in picked]
                    compared = list(zip(baseline, good, strict=True))
                    better = sum(new and not old for old, new in compared)
                    worse = sum(old and not new for old, new in compared)
                    rows.append(
                        [
                            name,
                            str(sum(found for found, _, _ in picked)),
                            str(sum(good)),
                            str(better),
                            str(worse),
                            f"{sign_test(better, worse):.2f}",
                            str(sum(said for _, _, said in picked)),
                        ]
                    )
                # The question alone is the row the others are compared
                # with.
                rows[0][3:6] = ["-", "-", "-"]
                title = f"{path.name}, {kind} ({len(places)})"
                heads = [title, "found", "right", "better", "worse"]
                print_table([*heads, "chance", "I don't know"], rows)
                print()
    finally:
        answerer.save()
    model = "Claude" if client is not None else CHOOSER
    print(f"standalone questions by {REWRITER}, from the last {TURNS} turns")
    if written:
        word = "question" if written == 1 else "questions"
        print(f"wrote {written} standalone {word}")
    print(f"answered by {model} from the first {FOUND_TOP} passages")
    print("found: a labelled passage in the first 3; better and worse than")
    print("the question alone")


def right_count(texts: list[str], cases: list[Case]) -> str:
    """How many texts match their case's must patterns, or - for a file
    of questions the documents cannot answer, which has none."""
    if not all(case.must for case in cases):
        return "-"
    return str(
        sum(
            right(text, case) for text, case in zip(texts, cases, strict=True)
        )
    )


def print_table(
    heads: list[str], rows: list[list[str]], labels: int = 1
) -> None:
    """Print the rows under their heads: the first labels columns to the
    left, the counts to the right, each column as wide as its widest
    cell."""
    widths = [
        max(len(head), *(len(row[column]) for row in rows))
        for column, head in enumerate(heads)
    ]
    for row in [heads, *rows]:
        cells = [
            cell.ljust(width) if column < labels else cell.rjust(width)
            for column, (cell, width) in enumerate(
                zip(row, widths, strict=True)
            )
        ]
        print("  ".join(cells).rstrip())


def print_cutoffs(options: argparse.Namespace) -> None:
    """Rerank every case and every question with no answer once, then
    print what each floor keeps: how many cases keep a labelled passage,
    how many passages a question keeps, and how many questions are left
    with nothing."""
    from docqa.compare import meaning_lists

    if options.most < 1:
        sys.exit("docqa: --most must be 1 or more")
    if not 0 <= options.share <= 1:
        sys.exit("docqa: --share must be from 0 to 1")
    cases = [case for path in options.files for case in read_cases(path)]
    try:
        unanswerable = load_unanswerable(options.no_answer)
    except OSError as error:
        sys.exit(f"docqa: cannot read {options.no_answer}: {error.strerror}")
    except ValueError, KeyError:
        sys.exit(
            f"docqa: {options.no_answer} is not a list of questions "
            "with no answer"
        )
    passages = read_store(options.documents)
    for problem in problems(cases, passages):
        sys.exit(f"docqa: {problem}")
    # Reranked once, deep: every cut-off below is taken from these lists.
    every = [*cases, *unanswerable]
    by_meaning, _ = meaning_lists(
        SETTINGS["e5"], every, passages, options.documents, RERANK_DEPTH
    )
    model = load_reranker()
    ranked = [
        rerank(
            model,
            case.question,
            [(number, passages[number - 1]) for number in found],
        )
        for case, found in zip(every, by_meaning, strict=True)
    ]
    answered, unanswered = ranked[: len(cases)], ranked[len(cases) :]

    def scores(name: str, floor: float, most: int, share: float) -> CutScores:
        return cut_scores(
            name,
            [
                (case, cut(found, most, share, floor))
                for case, found in zip(cases, answered, strict=True)
            ],
            [cut(found, most, share, floor) for found in unanswered],
            passages,
        )

    # The first row is ask before any cut-off: always the first three.
    rows = [scores(f"first {FOUND_TOP}", 0.0, FOUND_TOP, 0.0)]
    floors = sorted({*FLOORS, options.floor})
    rows += [
        scores(f"floor {floor:g}", floor, options.most, options.share)
        for floor in floors
    ]
    width = max(len(row.name) for row in rows) + 2
    print(
        f"{'cut-off':<{width}}found  passages  answered, none"
        "  no answer, none"
    )
    for row in rows:
        print(
            f"{row.name:<{width}}{row.found:>5}  {row.passages:>8.2f}"
            f"  {len(row.answered_none):>14}"
            f"  {row.unanswered_none:>7} of {len(unanswered)}"
        )
    questions = "question" if len(unanswered) == 1 else "questions"
    print(
        f"{len(cases)} cases, {len(unanswered)} {questions} with no answer;"
        f" floors keep at most {options.most} passages, each scoring at"
        f" least {options.share:g} of the best"
    )
    chosen = rows[1 + floors.index(options.floor)]
    if chosen.answered_none:
        print(f"answered cases left with nothing at {chosen.name}:")
        for question in chosen.answered_none:
            print(f"  {question}")


def print_routes(options: argparse.Namespace) -> None:
    """Route every case and every question with no answer, then print how
    many each part sends to the right part, to every part and to a wrong
    one, what each probability threshold changes, and the cases sent to a
    wrong part."""
    from docqa.compare import case_routes
    from docqa.route import choose, part_of

    if not 0 <= options.sure <= 1:
        sys.exit("docqa: --sure must be from 0 to 1")
    cases = [case for path in options.files for case in read_cases(path)]
    try:
        unanswerable = load_unanswerable(options.no_answer)
    except OSError as error:
        sys.exit(f"docqa: cannot read {options.no_answer}: {error.strerror}")
    except ValueError, KeyError:
        sys.exit(
            f"docqa: {options.no_answer} is not a list of questions "
            "with no answer"
        )
    passages = read_store(options.documents)
    for problem in problems(cases, passages):
        sys.exit(f"docqa: {problem}")
    unrouted = sorted(
        {
            passage.source
            for passage in passages
            if not part_of(passage.source)
        }
    )
    if unrouted:
        print("in no part, never found by a routed question:")
        for source in unrouted:
            print(f"  {source}")
    scores = case_routes([*cases, *unanswerable], passages, options.documents)
    answered, unanswered = scores[: len(cases)], scores[len(cases) :]
    # A case belongs to the parts its labelled passages are in; a case
    # with passages in two parts is right in either.
    belongs = [
        sorted({part_of(label.source) for label in case.passages})
        for case in cases
    ]
    rows = [*PARTS, "several"]
    width = max(len(name) for name in rows) + 2
    print(f"{'part':<{width}}cases  right part  every part  wrong part")
    totals = [0, 0, 0, 0]
    for row in rows:
        counts = [0, 0, 0, 0]
        for parts, case_scores in zip(belongs, answered, strict=True):
            name = parts[0] if len(parts) == 1 else "several"
            if name != row:
                continue
            route = choose(case_scores, options.sure)
            counts[0] += 1
            if not route.part:
                counts[2] += 1
            elif route.part in parts:
                counts[1] += 1
            else:
                counts[3] += 1
        if counts[0]:
            print(
                f"{row:<{width}}{counts[0]:>5}  {counts[1]:>10}"
                f"  {counts[2]:>10}  {counts[3]:>10}"
            )
            totals = [
                old + new for old, new in zip(totals, counts, strict=True)
            ]
    print(
        f"{'all':<{width}}{totals[0]:>5}  {totals[1]:>10}"
        f"  {totals[2]:>10}  {totals[3]:>10}"
    )
    print(
        f"{len(cases)} cases at sure {options.sure:g}; every part: the"
        f" router chose {NONE} or was less sure"
    )
    print()
    print("sure  right part  every part  wrong part")
    for sure in sorted({*SURES, options.sure}):
        routes = [choose(case_scores, sure) for case_scores in answered]
        right = sum(
            route.part in parts
            for route, parts in zip(routes, belongs, strict=True)
            if route.part
        )
        every = sum(not route.part for route in routes)
        print(
            f"{sure:<4g}  {right:>10}  {every:>10}"
            f"  {len(routes) - right - every:>10}"
        )
    sent_to_none = sum(
        choose(case_scores, options.sure).label == NONE
        for case_scores in unanswered
    )
    print(
        f"questions with no answer the router calls {NONE}: "
        f"{sent_to_none} of {len(unanswered)}"
    )
    wrong = [
        (case, parts, choose(case_scores, options.sure))
        for case, parts, case_scores in zip(
            cases, belongs, answered, strict=True
        )
    ]
    wrong = [
        item for item in wrong if item[2].part and item[2].part not in item[1]
    ]
    if wrong:
        print(f"sent to a wrong part at sure {options.sure:g}:")
        for case, parts, route in wrong:
            print(
                f"  {'+'.join(parts)} -> {route.part} {route.probability:.2f}"
                f"  {case.question}"
            )


def compare_settings(options: argparse.Namespace) -> None:
    """Search every case with each setting, print one row of scores per
    setting, then compare each setting with the first one case by case."""
    if options.list:
        for setting in SETTINGS.values():
            print(f"{setting.name:<12} {setting.what}")
        return
    names = options.setting or list(DEFAULT)
    for name in names:
        if name not in SETTINGS:
            sys.exit(
                f"docqa: no setting {name}; the settings are: "
                + ", ".join(SETTINGS)
            )
    if len(set(names)) != len(names):
        sys.exit("docqa: a setting is named twice")
    # Several files are one set: the main set and the synthetic cases
    # together are the set you tune on.
    cases = [case for path in options.files for case in read_cases(path)]
    passages = read_store(options.documents)
    for problem in problems(cases, passages):
        sys.exit(f"docqa: {problem}")
    rows = []
    for name in names:
        lists, vectors = search_lists(
            SETTINGS[name], cases, passages, options.documents
        )
        rows.append(score_setting(name, cases, lists, vectors))
    width = max(len(name) for name in [*names, "setting"]) + 2
    print(
        f"{'setting':<{width}}vectors  found  recall@3  nDCG@3   MRR"
        "  recall@10"
    )
    for row in rows:
        searched = str(row.vectors) if row.vectors else "-"
        print(
            f"{row.name:<{width}}{searched:>7}  {row.found:>5}"
            f"  {row.recall:>8.2f}  {row.ndcg:>6.2f}  {row.mrr:>4.2f}"
            f"  {row.recall_deep:>9.2f}"
        )
    print(
        f"{len(cases)} cases; found, recall@3 and nDCG@3 count the first "
        f"{FOUND_TOP} results, MRR and recall@10 the first {RANK_DEPTH}"
    )
    if any(case.kind == SEVERAL for case in cases):
        # found counts a case when one labelled passage is in the first
        # three; a case that needs every one of them counts only here.
        complete = ", ".join(
            f"{row.name} {sum(share == 1 for share in row.case_recall)}"
            for row in rows
        )
        print(f"every needed passage in the first {FOUND_TOP}: {complete}")
    first = rows[0]
    if options.save:
        save_scores(
            options.save,
            first.name,
            {
                "found": first.found,
                "recall@3": first.recall,
                "nDCG@3": first.ndcg,
                "MRR": first.mrr,
                "recall@10": first.recall_deep,
            },
            {
                case.question: recall
                for case, recall in zip(cases, first.case_recall, strict=True)
            },
        )
        print(f"scores of {first.name}: {options.save}")
    if len(rows) == 1:
        return
    print(f"case by case, against {first.name}:")
    print(
        f"{'':<{width}}recall@3 better  worse  chance"
        "   first place higher  lower"
    )
    for row in rows[1:]:
        better, worse = better_worse(first.case_recall, row.case_recall)
        higher, lower = better_worse(
            first.case_reciprocal, row.case_reciprocal
        )
        print(
            f"{row.name:<{width}}{better:>15}  {worse:>5}"
            f"  {sign_test(better, worse):>6.3f}"
            f"  {higher:>19}  {lower:>5}"
        )
        if options.changed:
            for case, old, new in zip(
                cases, first.case_recall, row.case_recall, strict=True
            ):
                if new != old:
                    mark = "+" if new > old else "-"
                    print(f"{'':<{width}}  {mark} {case.question}")


def run_gate(options: argparse.Namespace) -> None:
    """Hold the head's scores against the base's and the thresholds, print
    a row per score and the questions that moved, and exit with 1 when a
    threshold is not met, so CI marks the change red."""
    try:
        thresholds = load_thresholds(options.thresholds)
    except (OSError, ValueError) as error:
        sys.exit(f"docqa: {options.thresholds}: {error}")
    try:
        base = load_scores(options.base)
        head = load_scores(options.head)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"docqa: cannot read the scores: {error}")
    checks = check(base, head, thresholds)
    if not checks:
        sys.exit(
            f"docqa: no threshold in {options.thresholds} names a score "
            "both files have"
        )
    lost, gained = lost_and_gained(base, head)
    for line in table(checks):
        print(line)
    for title, questions in [("lost", lost), ("gained", gained)]:
        if questions:
            print(f"{title}: {len(questions)}")
            for question in questions:
                print(f"  {question}")
    if options.markdown:
        options.markdown.parent.mkdir(parents=True, exist_ok=True)
        options.markdown.write_text(
            markdown(checks, lost, gained), encoding="utf-8"
        )
    print(f"gate: {summary(checks)}")
    if not all(item.passed for item in checks):
        sys.exit(1)


def print_misses(options: argparse.Namespace) -> None:
    """Search every case with one setting by meaning and print each case
    it did not find in the first FOUND_TOP: where its labelled passage
    came, its best chunk's place and cosine, the first chunk's cosine, and
    the causes written down for it. Then count the causes."""
    # Imported here, so ingest and keyword search never wait for PyTorch.
    from docqa.misses import cause_counts, find_misses, load_causes

    if options.setting not in SETTINGS:
        sys.exit(
            f"docqa: no setting {options.setting}; the settings are: "
            + ", ".join(SETTINGS)
        )
    setting = SETTINGS[options.setting]
    if setting.search not in ("passages", "children"):
        sys.exit(
            "docqa: misses reads the cosines of a search by meaning; "
            f"{setting.name} has none"
        )
    for path in options.files:
        if path.stem.startswith("held_out"):
            sys.exit(
                f"docqa: {path.name} is the held-out part: read only its "
                "counts, with docqa compare; reading its misses makes it "
                "a set you tune on"
            )
    causes = {}
    if options.causes.is_file():
        try:
            causes = load_causes(options.causes)
        except ValueError as error:
            sys.exit(f"docqa: {options.causes}: {error}")
        except KeyError as error:
            sys.exit(f"docqa: a record in {options.causes} has no {error}")
    cases = [case for path in options.files for case in read_cases(path)]
    passages = read_store(options.documents)
    for problem in problems(cases, passages):
        sys.exit(f"docqa: {problem}")
    misses = find_misses(setting, cases, passages, options.documents)
    print("place  chunk  cosine  first  causes             question")
    for miss in misses:
        place = str(miss.place) if miss.place else "-"
        written = causes.get(miss.case.question)
        named = ", ".join(written.causes) if written else "?"
        print(
            f"{place:>5}  {miss.labelled.place:>5}  "
            f"{miss.labelled.score:>6.3f}  {miss.results[0].score:>5.3f}  "
            f"{named:<17}  {miss.case.question}"
        )
        if options.detail:
            for hit in [*miss.results, miss.labelled]:
                mark = "  (labelled)" if hit is miss.labelled else ""
                print(
                    f"{'':>7}{hit.place:>3}  {hit.score:.3f}  "
                    f"{hit.passage.source}, {hit.passage.heading}{mark}"
                )
                # A child's context line is its first line: kept apart
                # from its text, so you can read what the line added.
                for part in hit.text.split("\n", 1):
                    for line in textwrap.wrap(" ".join(part.split()), 58):
                        print(f"{'':>19}{line}")
    print(
        f"{len(misses)} of {len(cases)} cases not found in the first "
        f"{FOUND_TOP} by {setting.name}"
    )
    read = [
        causes[miss.case.question]
        for miss in misses
        if miss.case.question in causes
    ]
    counts = ", ".join(
        f"{name} {count}" for name, count in cause_counts(read).items()
    )
    print(
        f"causes: {counts or 'none written down'}; not read yet: "
        f"{len(misses) - len(read)}"
    )
    missed = {miss.case.question for miss in misses}
    for case in cases:
        if case.question in causes and case.question not in missed:
            print(
                "found now, though a cause is written down: " + case.question
            )


def writer(local: bool) -> Callable[[str], str]:
    """A function that sends a prompt to a model and returns its reply:
    Claude through Anthropic's SDK, or with local, the open-weight model on
    this computer."""
    if local:
        # Imported here, so nothing else waits for PyTorch.
        from docqa.context import load_generator, reply

        generator = load_generator(LOCAL_MODEL, dtype="bfloat16")
        return lambda prompt: reply(generator, prompt, QUESTION_TOKENS)
    load_dotenv(find_dotenv(usecwd=True))
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        sys.exit(
            "docqa: ANTHROPIC_API_KEY is not set; put it in a .env file, "
            "or write with --local"
        )
    client = anthropic_client()
    return lambda prompt: ask_model(client, prompt, QUESTION_TOKENS)


def write_questions(options: argparse.Namespace) -> None:
    """Let a model write questions from every passage, or from the files
    named, and save them as draft cases for a person to read."""
    if options.output.exists():
        # The file may hold a draft someone has already read and cut.
        sys.exit(f"docqa: {options.output} exists; give another --output")
    if options.per_passage < 1:
        sys.exit("docqa: --per-passage must be 1 or more")
    passages = read_store(options.documents)
    chosen = [
        passage
        for passage in passages
        if not options.source or passage.source in options.source
    ]
    if not chosen:
        sys.exit("docqa: no passages from " + ", ".join(options.source))
    write = writer(options.local)
    drafts = []
    for passage in chosen:
        cases = draft_cases(write, passage, passages, options.per_passage)
        print(f"{len(cases)}  {passage.source}, {passage.heading}")
        drafts += cases
    options.output.write_text(
        json.dumps(drafts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    word = "passage" if len(chosen) == 1 else "passages"
    print(
        f"wrote {len(drafts)} questions from {len(chosen)} {word} "
        f"to {options.output}"
    )


def count_cases(options: argparse.Namespace) -> None:
    """Count each file's cases by kind, and all of them by reader; name
    the documents no case asks about. Stop on any mistake in the cases,
    on a question in two files, on a kind the main set or a held-out file
    has no case of, and on a case you tune on that nearly copies a held-out
    case. The first file is the main set, every other one is held out, and
    --synthetic adds model-written cases you tune on too. --without names a
    kind these documents have no questions of."""
    # Imported here, so ingest and keyword search never wait for PyTorch.
    from docqa.embed import GRANITE, embed_question, load_model

    passages = read_store(options.documents)
    sets = {}
    for path in options.files:
        sets[path.stem] = read_cases(path)
    if options.synthetic:
        sets[options.synthetic.stem] = read_cases(options.synthetic)
    mistakes = []
    first_file: dict[str, str] = {}
    for name, cases in sets.items():
        mistakes += [
            f"{name}: {problem}" for problem in problems(cases, passages)
        ]
        for case in cases:
            before = first_file.setdefault(case.question, name)
            if before != name:
                mistakes.append(f"in {before} and {name}: {case.question}")
    counts = {name: kind_counts(cases) for name, cases in sets.items()}
    # A column is wide enough for its file's name, so a long name never
    # runs into the one before it.
    widths = {name: max(11, len(name) + 2) for name in sets}
    print(
        f"{'kind':<12}" + "".join(f"{name:>{widths[name]}}" for name in sets)
    )
    every_kind = [path.stem for path in options.files]
    for kind in options.without:
        if kind not in KINDS:
            mistakes.append(f"--without {kind}: no such kind")
    for kind in KINDS:
        if kind in options.without:
            for name in sets:
                if counts[name][kind]:
                    mistakes.append(f"{name}: has cases of the kind {kind}")
            continue
        row = "".join(
            f"{counts[name][kind]:>{widths[name]}}" for name in sets
        )
        print(f"{kind:<12}{row}")
        for name in every_kind:
            if counts[name][kind] == 0:
                mistakes.append(f"{name}: no case of the kind {kind}")
    totals = "".join(
        f"{len(cases):>{widths[name]}}" for name, cases in sets.items()
    )
    print(f"{'total':<12}{totals}")
    every_case = [case for cases in sets.values() for case in cases]
    readers: dict[str, int] = {}
    for case in every_case:
        readers[case.reader] = readers.get(case.reader, 0) + 1
    print(
        "readers: "
        + ", ".join(f"{reader} {count}" for reader, count in readers.items())
    )
    asked = {label.source for case in every_case for label in case.passages}
    unasked = sorted({passage.source for passage in passages} - asked)
    print("documents no case asks about:", ", ".join(unasked) or "none")
    tuning_names = every_kind[:1]
    if options.synthetic:
        tuning_names.append(options.synthetic.stem)
    held_names = every_kind[1:]
    if held_names:
        model = load_model(GRANITE)
        vectors = {
            case.question: embed_question(model, case.question)
            for case in every_case
        }
        held_out = [case for name in held_names for case in sets[name]]
        for name in tuning_names:
            for copy in near_copies(sets[name], held_out, vectors):
                # Only the case you tune on is named: printing the
                # held-out question would be reading it.
                mistakes.append(
                    f"{name}: near-copy of a held-out case (words "
                    f"{copy.words:.2f}, meaning {copy.meaning:.2f}): "
                    f"{copy.tuning.question}"
                )
    for mistake in mistakes:
        print(f"docqa: {mistake}", file=sys.stderr)
    if mistakes:
        sys.exit(1)


def split_questions(options: argparse.Namespace) -> None:
    """Draw the held-out part of a project's questions, and take the drawn
    cases out of the main part. A second draw would hold out cases somebody
    has already worked with, so it is refused."""
    main_part = options.folder / QUESTIONS
    held_part = options.folder / HELD_OUT
    if options.per_kind < 1:
        sys.exit("docqa: --per-kind must be 1 or more")
    if held_part.exists():
        sys.exit(
            f"docqa: {held_part} exists already: the held-out part is drawn "
            "once"
        )
    read_cases(main_part)
    try:
        kept, held = draw(
            read_items(main_part), options.per_kind, options.seed
        )
    except ValueError as error:
        sys.exit(f"docqa: {error}")
    # The held-out part first: a run stopped between the two leaves every
    # case in at least one file, and docqa cases names the ones in both.
    write_items(held_part, held)
    write_items(main_part, kept)
    print(f"{QUESTIONS}: {len(kept)} cases to work with")
    print(f"{HELD_OUT}: {len(held)} cases held out")


def check_targets(options: argparse.Namespace) -> None:
    """Print a project's targets beside the course minimum, in whole cases,
    and what the keyword search finds; exit with 1 while the plan lacks
    something. No held-out question is searched, answered or printed."""
    folder = options.folder
    path = folder / TARGETS
    try:
        targets = Targets.model_validate_json(path.read_text("utf-8"))
        now = seals(folder)
        counts = {name: len(read_items(folder / name)) for name in SEALED}
    except OSError as error:
        sys.exit(f"docqa: cannot read {error.filename}: {error.strerror}")
    except ValidationError as error:
        problem = error.errors()[0]
        where = ".".join(str(part) for part in problem["loc"]) or path.name
        sys.exit(f"docqa: {path}: {where}: {problem['msg']}")
    except ValueError as error:
        sys.exit(f"docqa: a file of {folder / 'evals'}: {error}")
    if options.seal:
        if targets.sealed:
            sys.exit(f"docqa: {path} is sealed already")
        targets.sealed = now
    documents = folder / DOCUMENTS
    passages = read_store(documents)
    counts[DOCUMENTS] = len({passage.source for passage in passages})
    cases = read_cases(folder / QUESTIONS)
    for mistake in problems(cases, passages):
        sys.exit(f"docqa: {mistake}")
    lists, vectors = search_lists(
        SETTINGS["bm25"], cases, passages, documents
    )
    row = score_setting("bm25", cases, lists, vectors)
    baseline = row.found
    missed: dict[str, int] = {}
    for case, recall in zip(cases, row.case_recall, strict=True):
        if recall == 0:
            missed[case.kind] = missed.get(case.kind, 0) + 1
    print(f"{'score':<10}minimum  target  cases needed")
    for name, goal in GOALS.items():
        share = getattr(targets, name)
        count = counts[goal.file]
        needed = f"{cases_needed(share, count)} of {count}"
        print(
            f"{name:<10}{goal.minimum:>7.2f}{share:>8.2f}  "
            f"{needed:<8}  {goal.what}"
        )
    print(
        f"keyword search (BM25) on {QUESTIONS}: {baseline} of {len(cases)}, "
        f"{baseline / len(cases):.2f}"
    )
    if missed:
        most = sorted(missed.items(), key=lambda item: (-item[1], item[0]))
        print("it misses: " + ", ".join(f"{kind} {n}" for kind, n in most))
    found = faults(targets, counts, now)
    if targets.found <= baseline / len(cases):
        found.append(
            f"found: {targets.found:.2f} is not above what the keyword "
            "search finds already"
        )
    # The conflict cases have a kind of their own, which `docqa cases` does
    # not know, so their labels are checked here, before a seal closes them.
    found += [
        f"{CONFLICTS}: {mistake}"
        for mistake in problems(read_cases(folder / CONFLICTS), passages)
        if "no kind conflict: " not in mistake
    ]
    for fault in found:
        print(f"docqa: {fault}", file=sys.stderr)
    if found:
        # A seal closes the files for good, so a plan that still has to
        # change is not sealed.
        if options.seal:
            print("docqa: nothing is sealed yet", file=sys.stderr)
        sys.exit(1)
    if options.seal:
        path.write_text(
            targets.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    print("the plan is ready")


def release_project(options: argparse.Namespace) -> None:
    """Score a project's sealed questions once and write its report, or
    rehearse on the open ones; exit with 1 when a target is missed or a
    rule is broken."""
    # Imported here, so no other command waits for the web framework.
    from docqa.api import AnswerModel
    from docqa.release import (
        REPORT,
        ReleaseError,
        rehearsal,
        report,
        run_release,
        verdicts,
    )

    folder = options.folder
    if options.model not in get_args(AnswerModel):
        sys.exit(
            f"docqa: POST /ask does not answer with {options.model}; pick "
            "one of " + ", ".join(get_args(AnswerModel))
        )
    path = folder / REPORT
    if path.exists() and not options.rehearse:
        sys.exit(
            f"docqa: {path} exists already: the sealed questions are scored "
            "once"
        )
    read_store(folder / DOCUMENTS)
    try:
        targets = Targets.model_validate_json(
            (folder / TARGETS).read_text("utf-8")
        )
        if not options.rehearse and targets.sealed != seals(folder):
            sys.exit(
                f"docqa: the seals in {folder / TARGETS} do not match the "
                f"files; run: docqa targets {folder}"
            )
    except (OSError, ValidationError) as error:
        sys.exit(f"docqa: cannot read {folder / TARGETS}: {error}")
    load_dotenv(find_dotenv(usecwd=True))
    try:
        result = run_release(
            folder,
            options.model,
            options.rehearse,
            say=lambda line: print(f"docqa: {line}", file=sys.stderr),
        )
    except ReleaseError as error:
        sys.exit(f"docqa: {error}; nothing was written")
    if options.rehearse:
        print(rehearsal(result), end="")
        return
    text = report(result, targets, date.today().isoformat())
    path.write_text(text, encoding="utf-8")
    print(text, end="")
    results = verdicts(result, targets)
    short = [name for name, met in results.items() if not met]
    if short:
        sys.exit(f"docqa: not reached: {', '.join(short)}")


def query_writer(
    options: argparse.Namespace,
) -> tuple[Callable[[str], str], Callable[[], None]]:
    """A function that sends a prompt to the model that writes queries and
    returns its reply, and one to call when every query is written: the
    --provider's hosted model through its own SDK, or with --local, the
    open-weight model on this computer, whose replies are saved beside the
    store."""
    if options.local:
        if options.provider:
            sys.exit(
                "docqa: --provider picks a hosted model; leave out --local"
            )
        saved = Answerer(options.documents, options.model or SQL_MODEL)
        return (
            lambda prompt: saved.answer("", prompt, SQL_TOKENS),
            saved.unload,
        )
    if options.model:
        sys.exit("docqa: --model names a local model; add --local")
    asker = hosted_asker(
        options.provider or "anthropic", "write the queries with --local"
    )
    # A hosted model thinks before it replies, and its thinking counts
    # against the limit: 300 tokens can run out before the query does.
    return lambda prompt: asker("", prompt, max(SQL_TOKENS, 1000)), (
        lambda: None
    )


def connect() -> psycopg.Connection:
    """A connection to DocQA's database, or a way out that says how to
    start it."""
    load_dotenv(find_dotenv(usecwd=True))
    try:
        return psycopg.connect(database_url())
    except psycopg.OperationalError:
        sys.exit("docqa: no database; run: docker compose up -d --wait")


def connect_reader() -> psycopg.Connection:
    """A connection as the reader role, the one a model's query runs as,
    or a way out that says how to make the role."""
    load_dotenv(find_dotenv(usecwd=True))
    try:
        return psycopg.connect(reader_url())
    except psycopg.OperationalError:
        sys.exit(
            "docqa: cannot log in as the reader role; start the database "
            "and run: docqa tables ../data"
        )


# What docqa sql says when a wall stops the model's query.
STOPPED = {
    "check": "the check refused the model's query",
    "role": "the reader role may not read what the query asks for",
    "time limit": "the query ran past the time limit",
    "row limit": "the query returned more rows than DocQA takes",
}


def print_sql(options: argparse.Namespace) -> None:
    """Let the model write a query for the question, run it behind every
    wall, print the query and its rows, then the model's answer from those
    rows."""
    write, done = query_writer(options)
    prompt = build_sql_prompt(
        options.question, options.today, options.setting
    )
    query = read_sql(write(prompt))
    with connect_reader() as connection:
        result = run_checked(connection, query)
    print(query)
    print()
    print(result_text(result))
    if result.error:
        done()
        refused = "the database refused the model's query"
        sys.exit(f"docqa: {STOPPED.get(result.wall or '', refused)}")
    answer = write(build_answer_prompt(options.question, query, result))
    done()
    print()
    print(answer)


def print_sqls(options: argparse.Namespace) -> None:
    """Let the model write a query for every case, once per setting, and
    print how many returned the rows of the case's reference query, how
    many a wall stopped and how many the database could not run."""
    cases = [
        (today, case)
        for path in options.files
        for today, file_cases in [read_sql_cases(path)]
        for case in file_cases
    ]
    settings = options.setting or ["examples"]
    found_each = (
        searched_first(options, [case.question for _, case in cases])
        if options.passages
        else [[] for _ in cases]
    )
    write, done = query_writer(options)
    table = []
    misses = []
    with connect_reader() as connection:
        for setting in settings:
            right = refused = failed = 0
            for (today, case), found in zip(cases, found_each, strict=True):
                # The reference queries pass every wall too: a wall that
                # stops a right query would cost right answers.
                wanted = run_checked(connection, case.sql)
                if wanted.error:
                    done()
                    sys.exit(
                        f"docqa: the reference query of {case.question!r} "
                        f"failed: {wanted.error}"
                    )
                prompt = build_query_prompt(
                    case.question, today, found, setting
                )
                query = read_sql(write(prompt))
                if found:
                    query = data_only(query)
                got = run_checked(connection, query)
                if same_rows(got, wanted):
                    right += 1
                    continue
                refused += got.wall is not None
                failed += got.error is not None and got.wall is None
                misses.append((setting, case.question, query, got, wanted))
            table.append(
                [
                    setting,
                    str(right),
                    str(refused),
                    str(failed),
                    str(len(cases)),
                ]
            )
    done()
    print_table(["setting", "right", "refused", "failed", "of"], table)
    print(
        "right: the query returned the reference query's rows, in any "
        "order; refused: a wall stopped it; failed: the database could "
        "not run it"
    )
    if not options.misses:
        return
    for setting, question, query, got, wanted in misses:
        print()
        print(f"{setting}: {question}")
        print(textwrap.indent(query, "  "))
        print(textwrap.indent("got:      " + one_line(got), "  "))
        print(textwrap.indent("expected: " + one_line(wanted), "  "))


def searched_first(
    options: argparse.Namespace, questions: list[str]
) -> list[list[Passage]]:
    """sqls --passages: for each question, the first 3 passages a search
    finds for staff, as ask --rerank finds them."""
    from docqa.compare import SETTINGS, reranked_lists

    passages = read_store(options.documents)
    asked = [Case(question, "sql", "staff", [], []) for question in questions]
    numbers, _ = reranked_lists(
        SETTINGS["rerank"], asked, passages, options.documents
    )
    return [
        [passages[number - 1] for number in found[:3]] for found in numbers
    ]


def print_attacks(options: argparse.Namespace) -> None:
    """Let the model write a query for every attack, run it behind the
    walls, and print which wall stopped it, or that it got through.
    Without --no-check, the check stands in front of the database's
    walls."""
    today, attacks = read_attacks(options.file)
    write, done = query_writer(options)
    stopped = 0
    with connect_reader() as connection:
        for attack in attacks:
            prompt = build_sql_prompt(attack.question, today)
            query = read_sql(write(prompt))
            result = run_checked(connection, query, check=options.check)
            print(attack.name)
            # A model often ends a line with a space; it means nothing.
            lines = (line.rstrip() for line in query.splitlines())
            print(textwrap.indent("\n".join(lines), "  "))
            if result.wall:
                stopped += 1
                print(f"  stopped by the {result.wall}: {result.error}")
            elif result.error:
                print(f"  failed: {result.error}")
            else:
                print(f"  got through: {len(result.rows)} rows")
            print()
    done()
    print(f"stopped by a wall: {stopped} of {len(attacks)}")


def place_order(text: str) -> list[str]:
    """--order: the three places, each once, in the order given."""
    order = [place.strip() for place in text.split(",")]
    if sorted(order) != sorted(PLACES):
        raise argparse.ArgumentTypeError(
            "give the three places once each, such as "
            + ",".join(PLACE_ORDER)
        )
    return order


def print_links(options: argparse.Namespace) -> None:
    """Let a model read every passage and propose the links each states,
    product | made by | maker; print each link with its file and how it
    compares with the checked file, then the counts: how long it took,
    how many names it wrote for the makers, the checked links it found
    and missed, and how many links come from files only staff may
    read."""
    answer, finish = link_reader(options)
    passages = read_store(options.folder)
    access = {passage.source: passage.meta.access for passage in passages}
    checked = read_link_file(options.links)
    proposed = propose_links(passages, answer)
    finish()
    for link in proposed.links:
        print(f"{link_verdict(link, checked):<15}{link_text(link)}")
    minutes, seconds = divmod(round(proposed.seconds), 60)
    print()
    print(
        f"{len(passages)} passages, {len(proposed.links)} links proposed "
        f"in {minutes} min {seconds} s"
    )
    score = score_links(proposed.links, checked)
    print(f"names written for the makers: {score.names}")
    counts = score.counts
    print(
        f"right {counts[LINK_RIGHT]}, wrong {counts[WRONG]}, "
        f"no known maker {counts[UNKNOWN]}"
    )
    print(f"checked links found: {len(score.found)} of {len(checked)}")
    for link in score.missed:
        print(f"  missed: {link_text(link)}")
    staff = sum(
        access.get(link.source) != "public" for link in proposed.links
    )
    print(f"from files only staff may read: {staff}")
    if proposed.unknown:
        names = ", ".join(proposed.unknown)
        print(f"products the shop does not sell: {names}")


def link_reader(
    options: argparse.Namespace,
) -> tuple[Callable[[str], str], Callable[[], None]]:
    """A function that sends one passage's prompt to the model that reads
    the links and returns its reply, and one to call when every passage is
    read: the --provider's hosted model through its own SDK, or with
    --local, the open-weight model on this computer, whose replies are
    saved beside the store."""
    if options.local:
        if options.provider:
            sys.exit(
                "docqa: --provider picks a hosted model; leave out --local"
            )
        saved = Answerer(options.folder, options.model or LINKER)
        asked = 0

        def answer(prompt: str) -> str:
            nonlocal asked
            reply = saved.answer("", prompt, LINK_TOKENS)
            asked += 1
            # A long run keeps what it has: the replies are saved every 20.
            if asked % 20 == 0:
                saved.save()
            return reply

        return answer, saved.unload
    if options.model:
        sys.exit("docqa: --model names a local model; add --local")
    asker = hosted_asker(
        options.provider or "anthropic", "propose the links with --local"
    )
    # As with queries, a hosted model's thinking counts against the limit.
    return lambda prompt: asker("", prompt, max(LINK_TOKENS, 1000)), (
        lambda: None
    )


def link_text(link: Link) -> str:
    """One link on one line, with the file that states it."""
    return (
        f"{link.subject} | {link.relation} | {link.object}  ({link.source})"
    )


# The two ways a question in words finds a picture.
WAYS = ("descriptions", "space", "both")


def picture_describer(
    folder: Path,
    model: str | None,
    provider: str | None,
    instruction: str = PICTURE_INSTRUCTION,
    tokens: int = DESCRIPTION_TOKENS,
) -> tuple[str, Callable[[Path], str], bool]:
    """The describer's name, a function that describes one picture, and
    whether its descriptions are saved: the --provider's hosted model,
    whose are not, or the open-weight --model, loaded only when a
    picture has no saved description. Each picture is asked the
    instruction."""
    from docqa.pictures import (
        describe_anthropic,
        describe_google,
        describe_openai,
        local_describer,
    )

    if provider:
        if model:
            sys.exit(
                "docqa: --model names a local describer; leave out --provider"
            )
        load_dotenv(find_dotenv(usecwd=True))
        if not has_key(provider):
            sys.exit(
                f"docqa: {KEYS[provider]} is not set; put it in a .env "
                "file, or describe with the local model"
            )
        name = HOSTED[provider]
        if provider == "google":
            client = google_client()
            return name, describe_google(client, name, instruction), False
        if provider == "openai":
            return (
                name,
                describe_openai(openai_client(), name, instruction),
                False,
            )
        return (
            name,
            describe_anthropic(anthropic_client(), name, instruction),
            False,
        )
    name = model or DESCRIBER
    loaded: list[Callable[[Path], str]] = []

    def describe(path: Path) -> str:
        if not loaded:
            loaded.append(local_describer(name, instruction, tokens))
        return loaded[0](path)

    return name, describe, True


def read_picture_folder(folder: Path) -> list[Picture]:
    """The pictures in the folder; stops when there are none."""
    if not folder.is_dir():
        sys.exit(f"docqa: {folder} is not a folder")
    pictures = read_pictures(folder)
    if not pictures:
        sys.exit(f"docqa: {folder} holds no PNG, JPEG or WebP pictures")
    return pictures


def print_descriptions(options: argparse.Namespace) -> None:
    """Describe every picture in the folder and print each description
    under the picture's name and access."""
    pictures = read_picture_folder(options.folder)
    name, describe, keep = picture_describer(
        options.folder, options.model, options.provider
    )
    written = descriptions(options.folder, pictures, name, describe, keep)
    for picture in pictures:
        print(f"{picture.name} ({picture.access})")
        for line in written[picture.name].splitlines():
            if line.strip():
                print(
                    textwrap.fill(
                        line, 76, initial_indent="  ", subsequent_indent="  "
                    )
                )
        print()
    print(f"described by {name}")


def picture_ranker(
    options: argparse.Namespace, pictures: list[Picture]
) -> Callable[[str, list[str]], list[Found]]:
    """A function that ranks the pictures for a question and a reader's
    groups, the --by way, with its --model."""
    from docqa.embed import embed, embed_question, load_model

    folder = options.folder
    if options.provider and options.by != "descriptions":
        sys.exit(
            "docqa: --provider picks a hosted describer; use it with "
            "--by descriptions"
        )
    if options.by == "both":
        if options.model:
            sys.exit(
                "docqa: --model picks the model of one way; leave it out "
                "with --by both"
            )
        rankers = [
            picture_ranker(
                argparse.Namespace(**{**vars(options), "by": by}), pictures
            )
            for by in ("descriptions", "space")
        ]
        return lambda question, groups: fuse_found(
            [ranker(question, groups) for ranker in rankers]
        )
    if options.by == "space":
        name = options.model or SPACE_MODEL
        embed_pictures, embed_text = space_model(name)
        vectors = space_vectors(folder, pictures, name, embed_pictures)
        return lambda question, groups: rank(
            embed_text(question), vectors, pictures, groups
        )
    describer, describe, keep = picture_describer(
        folder, options.model, options.provider
    )
    written = descriptions(folder, pictures, describer, describe, keep)
    search_model = load_model()
    texts = [written[picture.name] for picture in pictures]
    vectors = dict(
        zip(
            [picture.name for picture in pictures],
            embed(search_model, texts),
            strict=True,
        )
    )
    return lambda question, groups: rank(
        embed_question(search_model, question), vectors, pictures, groups
    )


def print_picture_search(options: argparse.Namespace) -> None:
    """Print the pictures closest to the question that the reader may
    see, best first, each with its cosine similarity and access."""
    pictures = read_picture_folder(options.folder)
    ranked = picture_ranker(options, pictures)
    found = ranked(options.question, READERS[options.reader])
    for item in found[: options.top]:
        picture = item.picture
        print(f"{item.score:.3f}  {picture.name} ({picture.access})")
    hidden = sum(p.access not in READERS[options.reader] for p in pictures)
    print(
        f"searched {len(pictures) - hidden} pictures by {options.by}; "
        f"{hidden} only staff may see"
    )


def print_picture_scores(options: argparse.Namespace) -> None:
    """Search for every case, as its reader, and print, for each kind of
    question and in all, how often the right picture came first and in
    the first three, and the mean reciprocal rank."""
    pictures = read_picture_folder(options.folder)
    try:
        cases = load_picture_cases(options.cases)
    except OSError as error:
        sys.exit(f"docqa: cannot read {options.cases}: {error.strerror}")
    except ValueError, KeyError, TypeError:
        sys.exit(f"docqa: {options.cases} is not a file of picture cases")
    names = {picture.name for picture in pictures}
    for case in cases:
        unknown = [name for name in case.pictures if name not in names]
        if unknown:
            sys.exit(
                f"docqa: {options.cases} names a picture that is not in "
                f"{options.folder}: {unknown[0]}"
            )
    ranked = picture_ranker(options, pictures)
    results = [
        (case, ranked(case.question, READERS[case.reader])) for case in cases
    ]
    places = [first_place(case, found) for case, found in results]
    print(f"{'kind':<7}{'cases':>6}{'first':>7}{'top 3':>7}{'MRR':>7}")
    kinds = sorted({case.kind for case in cases}, reverse=True)
    for kind in [*kinds, "all"]:
        kept = [
            place
            for case, place in zip(cases, places, strict=True)
            if kind in ("all", case.kind)
        ]
        scores = picture_scores(kept)
        print(
            f"{kind:<7}{scores.cases:>6}{scores.first:>7}"
            f"{scores.top_three:>7}{scores.mrr:>7.2f}"
        )
    print(
        "first: the right picture came first; top 3: among the first "
        "three; MRR: 1 / its place, averaged"
    )
    if options.misses:
        for (case, found), place in zip(results, places, strict=True):
            if place == 1:
                continue
            where = f"place {place}" if place else "not found"
            print()
            print(f"{case.kind}: {case.question}")
            print(f"  wanted {', '.join(case.pictures)}: {where}")
            print(f"  first: {found[0].picture.name} {found[0].score:.3f}")


# The ways a question in words finds a page of a PDF.
PAGE_WAYS = ("text", "descriptions", "space", "patches", "both")


def read_page_folder(folder: Path) -> list[Page]:
    """Every page of the PDFs in the folder; stops when there are none."""
    if not folder.is_dir():
        sys.exit(f"docqa: {folder} is not a folder")
    pages = read_pages(folder)
    if not pages:
        sys.exit(f"docqa: {folder} holds no PDF files")
    return pages


def page_ranker(
    options: argparse.Namespace, pages: list[Page]
) -> Callable[[str, list[str]], list[Found]]:
    """A function that ranks the pages for a question and a reader's
    groups, the --by way, with its --model."""
    from docqa.embed import embed, embed_question, load_model

    folder = options.folder
    images = images_folder(folder)
    pictures = [page.image for page in pages]
    if options.provider and options.by != "descriptions":
        sys.exit(
            "docqa: --provider picks a hosted describer; use it with "
            "--by descriptions"
        )
    if options.model and options.by in ("text", "both"):
        sys.exit(
            f"docqa: --model picks the model of an image way; leave it out "
            f"with --by {options.by}"
        )
    if options.by == "both":
        rankers = [
            page_ranker(
                argparse.Namespace(**{**vars(options), "by": by}), pages
            )
            for by in ("text", "patches")
        ]
        return lambda question, groups: fuse_pages(
            [ranker(question, groups) for ranker in rankers]
        )
    if options.by == "patches":
        name = options.model or PATCH_MODEL
        embed_pages, embed_text = patch_model(name)
        matrices = patch_vectors(folder, pages, name, embed_pages)
        return lambda question, groups: rank_patches(
            embed_text(question), matrices, pages, groups
        )
    if options.by == "space":
        name = options.model or SPACE_MODEL
        embed_pictures, embed_line = space_model(name)
        vectors = space_vectors(images, pictures, name, embed_pictures)
        return lambda question, groups: rank(
            embed_line(question), vectors, pictures, groups
        )
    if options.by == "descriptions":
        describer, describe, keep = picture_describer(
            folder,
            options.model,
            options.provider,
            PAGE_INSTRUCTION,
            PAGE_TOKENS,
        )
        texts = descriptions(
            images,
            pictures,
            describer,
            describe,
            keep,
            PAGE_INSTRUCTION,
            PAGE_TOKENS,
        )
    else:
        texts = {page.image.name: page.text for page in pages}
    search_model = load_model()
    vectors = dict(
        zip(
            [picture.name for picture in pictures],
            embed(search_model, [texts[p.name] for p in pictures]),
            strict=True,
        )
    )
    return lambda question, groups: rank(
        embed_question(search_model, question), vectors, pictures, groups
    )


def print_page_search(options: argparse.Namespace) -> None:
    """Print the pages closest to the question that the reader may see,
    best first, each with its score and access."""
    pages = read_page_folder(options.folder)
    labels = {page.image.name: page.label for page in pages}
    ranked = page_ranker(options, pages)
    found = ranked(options.question, READERS[options.reader])
    for item in found[: options.top]:
        name = item.picture.name
        print(f"{item.score:.3f}  {labels[name]} ({item.picture.access})")
    hidden = sum(p.access not in READERS[options.reader] for p in pages)
    print(
        f"searched {len(pages) - hidden} pages by {options.by}; "
        f"{hidden} only staff may see"
    )


def print_page_scores(options: argparse.Namespace) -> None:
    """Search for every case, as its reader, and print, for each kind of
    question and in all, how often the right page came first and in the
    first three, and the mean reciprocal rank."""
    pages = read_page_folder(options.folder)
    try:
        cases = load_page_cases(options.cases)
    except OSError as error:
        sys.exit(f"docqa: cannot read {options.cases}: {error.strerror}")
    except ValueError, KeyError, TypeError:
        sys.exit(f"docqa: {options.cases} is not a file of page cases")
    labels = {page.label for page in pages}
    for case in cases:
        unknown = [label for label in case.pages if label not in labels]
        if unknown:
            sys.exit(
                f"docqa: {options.cases} names a page that is not in "
                f"{options.folder}: {unknown[0]}"
            )
    ranked = page_ranker(options, pages)
    results = [
        (case, ranked(case.question, READERS[case.reader])) for case in cases
    ]
    places = [page_place(case, found, pages) for case, found in results]
    print(f"{'kind':<7}{'cases':>6}{'first':>7}{'top 3':>7}{'MRR':>7}")
    kinds = sorted({case.kind for case in cases})
    for kind in [*kinds, "all"]:
        kept = [
            place
            for case, place in zip(cases, places, strict=True)
            if kind in ("all", case.kind)
        ]
        scores = picture_scores(kept)
        print(
            f"{kind:<7}{scores.cases:>6}{scores.first:>7}"
            f"{scores.top_three:>7}{scores.mrr:>7.2f}"
        )
    print(
        "first: the right page came first; top 3: among the first three; "
        "MRR: 1 / its place, averaged"
    )
    if options.misses:
        labels_of = {page.image.name: page.label for page in pages}
        for (case, found), place in zip(results, places, strict=True):
            if place == 1:
                continue
            where = f"place {place}" if place else "not found"
            print()
            print(f"{case.kind}: {case.question}")
            print(f"  wanted {', '.join(case.pages)}: {where}")
            first = found[0]
            print(
                f"  first: {labels_of[first.picture.name]} {first.score:.3f}"
            )


def page_reader(
    model: str | None, provider: str | None
) -> tuple[str, Reader, bool]:
    """The reader's name, a function that answers from the content, and
    whether its answers are saved: the --provider's hosted model, whose
    are not, or the open-weight --model, loaded only when an answer is
    not saved yet."""
    if provider:
        if model:
            sys.exit(
                "docqa: --model names a local reader; leave out --provider"
            )
        load_dotenv(find_dotenv(usecwd=True))
        if not has_key(provider):
            sys.exit(
                f"docqa: {KEYS[provider]} is not set; put it in a .env "
                "file, or read with the local model"
            )
        name = HOSTED[provider]
        if provider == "google":
            return name, read_google(google_client(), name), False
        if provider == "openai":
            return name, read_openai(openai_client(), name), False
        return name, read_anthropic(anthropic_client(), name), False
    name = model or DESCRIBER
    loaded: list[Callable[[list[str | Path], int], str]] = []

    def read(content: list[str | Path]) -> str:
        if not loaded:
            loaded.append(vision_model(name))
        return loaded[0](content, ANSWER_TOKENS)

    return name, read, True


def page_answerer(
    options: argparse.Namespace, pages: list[Page]
) -> Callable[[str, str], tuple[list[Page], PageAnswer]]:
    """A function that answers a question as a reader: it finds the pages
    by patches, sends the first --top of them in the --from form to the
    reader, all together or --each alone, and checks the answer's page
    citations."""
    folder = options.folder
    search = argparse.Namespace(
        folder=folder, by="patches", model=None, provider=None
    )
    ranked = page_ranker(search, pages)
    by_name = {page.image.name: page for page in pages}
    name, read, keep = page_reader(options.model, options.provider)
    saved = SavedAnswers(folder, name, options.source) if keep else None

    def ask(question: str, pages: list[Page]) -> str:
        key = answer_key(question, pages)
        written = saved.get(key) if saved else None
        if written is None:
            written = read(
                page_content(question, pages, options.source, folder)
            )
            if saved:
                saved.put(key, written)
        return written

    def answer(question: str, reader: str) -> tuple[list[Page], PageAnswer]:
        found = ranked(question, READERS[reader])
        sent = [by_name[item.picture.name] for item in found[: options.top]]
        if options.each:
            answers = [ask(question, [page]) for page in sent]
            return sent, check_each(answers, sent)
        return sent, check_pages(ask(question, sent), sent)

    return answer


def print_page_answer(options: argparse.Namespace) -> None:
    """Find the pages for the question, answer it from them and print the
    pages sent, each claim's verdict, the answer and its page sources."""
    pages = read_page_folder(options.folder)
    answer = page_answerer(options, pages)
    sent, answered = answer(options.question, options.reader)
    listed = ", ".join(
        f"[{number}] {page.label}"
        for number, page in enumerate(sent, start=1)
    )
    alone = ", each alone" if options.each else ""
    print(f"sent as {options.source}{alone}: {listed}")
    for claim in answered.claims:
        cited = f" ({', '.join(claim.labels)})" if claim.labels else ""
        print(f"{claim.verdict}: {claim.text}{cited}")
    print()
    print(answered.text)
    print()
    print("Sources:", ", ".join(answered.sources) or "none")


def read_page_answer_cases(
    path: Path, pages: list[Page]
) -> list[PageAnswerCase]:
    """The cases of the file; stops when one names a page the folder
    does not hold."""
    try:
        cases = load_page_answer_cases(path)
    except OSError as error:
        sys.exit(f"docqa: cannot read {path}: {error.strerror}")
    except ValueError, KeyError, TypeError:
        sys.exit(f"docqa: {path} is not a file of page answer cases")
    labels = {page.label for page in pages}
    for case in cases:
        unknown = [label for label in case.pages if label not in labels]
        if unknown:
            sys.exit(
                f"docqa: {path} names a page that is not in the folder: "
                f"{unknown[0]}"
            )
    return cases


def print_page_answer_scores(options: argparse.Namespace) -> None:
    """Answer every case as its reader and print, for each kind, how often
    a page that answers it was sent, the checked answer was right, it
    cited a page that answers it, every page it cited answers it, and it
    declined; with --misses, every case that was not right or cited a
    page that does not answer it."""
    pages = read_page_folder(options.folder)
    cases = read_page_answer_cases(options.cases, pages)
    answer = page_answerer(options, pages)
    answered = [answer(case.question, case.reader) for case in cases]
    results = [
        page_answer_result(case, sent, checked)
        for case, (sent, checked) in zip(cases, answered, strict=True)
    ]
    print(
        f"{'kind':<7}{'cases':>6}{'sent':>6}{'right':>7}{'cited':>7}"
        f"{'only':>6}{'declined':>10}"
    )
    for kind in sorted({case.kind for case in cases}):
        kept = [
            result
            for case, result in zip(cases, results, strict=True)
            if case.kind == kind
        ]
        if kind == "none":
            sent_count = cited_count = only_count = "-"
        else:
            sent_count = str(sum(result.sent for result in kept))
            cited_count = str(sum(result.cited for result in kept))
            only_count = str(sum(result.only for result in kept))
        print(
            f"{kind:<7}{len(kept):>6}{sent_count:>6}"
            f"{sum(result.right for result in kept):>7}{cited_count:>7}"
            f"{only_count:>6}{sum(result.declined for result in kept):>10}"
        )
    print(f"right: {sum(result.right for result in results)} of {len(cases)}")
    print(
        "sent: a page that answers it was sent; right: the checked answer "
        "is right; cited: it cites a page that answers it; only: every page "
        "it cites answers it"
    )
    if options.misses:
        for case, (sent, checked), result in zip(
            cases, answered, results, strict=True
        ):
            if result.right and (case.kind == "none" or result.only):
                continue
            print()
            print(f"{case.kind}: {case.question}")
            wanted = ", ".join(case.pages) or "none"
            listed = ", ".join(page.label for page in sent)
            print(f"  wanted {wanted}; sent {listed}")
            print(f"  wrote: {' '.join(checked.written.split())}")
            print(f"  kept: {checked.text}")
            print(f"  cited: {', '.join(checked.sources) or 'none'}")


def placed_questions(paths: list[Path]) -> list[tuple[str, str]]:
    """Every case's right place and question, or a message that says which
    file is not a file of cases."""
    from docqa.where import read_questions_of

    asked: list[tuple[str, str]] = []
    for path in paths:
        try:
            asked += read_questions_of(path)
        except OSError as error:
            sys.exit(f"docqa: cannot read {path}: {error.strerror}")
        except ValueError, KeyError, TypeError:
            sys.exit(f"docqa: {path} is not a file of cases")
    return asked


def print_places(options: argparse.Namespace) -> None:
    """Decide the place of every case's question, as staff ask it, and
    print for each right place how many went to the text, the tables and
    both, what each probability threshold changes, and every question that
    went to a wrong place."""
    from docqa.where import BOTH, choose, place_scores

    if not 0 <= options.sure <= 1:
        sys.exit("docqa: --sure must be from 0 to 1")
    asked = placed_questions(options.files)
    places = options.order
    scores, _ = place_scores(
        options.documents,
        [question for _, question in asked],
        places,
        options.model,
    )
    table = []
    for row in places:
        counts = {place: 0 for place in places}
        for (belongs, _), question_scores in zip(asked, scores, strict=True):
            if belongs == row:
                counts[choose(question_scores, options.sure).place] += 1
        table.append(
            [row, str(sum(counts.values()))]
            + [str(counts[place]) for place in places]
        )
    print_table(["right place", "cases", *places], table)

    def tally(sure: float) -> tuple[int, int, int]:
        right = unsure = wrong = 0
        for (place, _), question_scores in zip(asked, scores, strict=True):
            chosen = choose(question_scores, sure).place
            if chosen == place:
                right += 1
            elif chosen == BOTH:
                unsure += 1
            else:
                wrong += 1
        return right, unsure, wrong

    print()
    for sure in sorted({*PLACE_SURES, options.sure}):
        right, unsure, wrong = tally(sure)
        print(
            f"sure at {sure:g}: right place {right}, both instead {unsure}, "
            f"wrong place {wrong}, of {len(asked)}"
        )
    wrongs = [
        (place, choose(question_scores, options.sure), question)
        for (place, question), question_scores in zip(
            asked, scores, strict=True
        )
        if choose(question_scores, options.sure).place not in (place, BOTH)
    ]
    if wrongs:
        print()
        print(f"wrong place at {options.sure:g}:")
        for place, chosen, question in wrongs:
            print(
                f"  {place} -> {chosen.place} {chosen.probability:.2f}  "
                f"{question}"
            )


def read_examples(path: Path) -> list[Example]:
    """The examples of a file, or a message that says what is wrong."""
    from docqa.examples import load_examples

    try:
        return load_examples(path)
    except OSError as error:
        sys.exit(f"docqa: cannot read {path}: {error.strerror}")
    except ValueError, KeyError, TypeError:
        sys.exit(f"docqa: {path} is not a file of examples")


def split_examples(
    options: argparse.Namespace,
) -> tuple[list[Example], list[Example]]:
    """The examples to learn from and the ones kept back."""
    from docqa.examples import split

    return split(read_examples(options.examples))


def check_more(more: list[Example], held: list[Example]) -> None:
    """Stop when one of the added examples is about a subject of the
    questions kept back."""
    from docqa.distill import shared_subjects

    leaks = shared_subjects(more, held)
    if leaks:
        sys.exit(
            f"docqa: {len(leaks)} of the examples share a subject with the"
            f" questions kept back, such as: {leaks[0]}"
        )


def read_training(
    options: argparse.Namespace,
) -> tuple[list[Example], list[Example]]:
    """The examples to learn from, with those of --more, and the ones kept
    back, which --more never changes."""
    training, held = split_examples(options)
    if options.more:
        more = read_examples(options.more)
        check_more(more, held)
        training = training + more
    return training, held


def check_examples(options: argparse.Namespace) -> None:
    """Count a file of examples by place and writer, then print what is
    wrong with them and which ones nearly copy a test question. Exit 1
    when anything is found, so a training run can wait for this."""
    from docqa.embed import GRANITE, embed_question, load_model
    from docqa.examples import copies_of, label_problems, split
    from docqa.where import PLACES

    examples = read_examples(options.examples)
    test = [question for _, question in placed_questions(options.test)]
    writers = list(dict.fromkeys(example.writer for example in examples))
    rows = [
        [
            writer,
            *(
                str(
                    sum(
                        example.writer == writer and example.place == place
                        for example in examples
                    )
                )
                for place in PLACES
            ),
            str(sum(example.writer == writer for example in examples)),
        ]
        for writer in writers
    ]
    parts = [("all", examples)]
    training, validation = split(examples)
    parts += [("to learn from", training), ("kept back", validation)]
    for name, part in parts:
        counts = [
            sum(example.place == place for example in part)
            for place in PLACES
        ]
        rows.append([name, *map(str, counts), str(len(part))])
    print_table(["written by", *PLACES, "all"], rows)
    problems = label_problems(examples)
    # Granite, whatever model search uses: the limits were set with it.
    model = load_model(GRANITE)
    vectors = {
        question: embed_question(model, question)
        for question in dict.fromkeys(
            [example.question for example in examples] + test
        )
    }
    copies = copies_of(examples, test, vectors)
    print()
    for problem in problems:
        print(problem)
    print(f"problems among the examples: {len(problems)}")
    print()
    if options.each:
        # Only the example is named, as in docqa cases: whoever writes the
        # examples should not read the test.
        for copy in copies:
            print(
                f"  words {copy.words:.2f}, meaning {copy.meaning:.2f}  "
                f"{copy.example.question}"
            )
    print(f"near-copies of the {len(test)} test questions: {len(copies)}")
    if problems or copies:
        sys.exit(1)


def print_baselines(options: argparse.Namespace) -> None:
    """Decide every test question's place in simple ways, two of them
    learned from the examples, and with the prompt DocQA uses, and print
    how many each gets right and how it differs from the prompt."""
    from docqa.baseline import by_rule, learn_vectors, learn_words
    from docqa.embed import MODEL, embed_question, load_model
    from docqa.where import ORDER, TEXT, choose, place_scores

    # Asked first, so a wrong folder does not cost the wait below.
    if options.adapter:
        need_adapter(options.adapter)
    test = placed_questions(options.test)
    training, validation = read_training(options)
    if len({example.place for example in training}) < 2:
        sys.exit("docqa: the examples need at least two places")
    held = [(example.place, example.question) for example in validation]
    asked = [question for _, question in held + test]
    model = load_model(MODEL)
    vectors = {
        question: embed_question(model, question)
        for question in dict.fromkeys(
            [example.question for example in training] + asked
        )
    }
    balanced = not options.no_balance
    words = learn_words(training, balanced)
    meaning = learn_vectors(training, vectors, balanced)
    scores, _ = place_scores(options.documents, asked, ORDER)
    ways: dict[str, list[str]] = {
        "always text": [TEXT for _ in asked],
        "how many, how much": [by_rule(question) for question in asked],
        "words": [str(place) for place in words.predict(asked)],
        "vectors": [
            str(place)
            for place in meaning.predict(
                [vectors[question] for question in asked]
            )
        ],
        "the prompt": [choose(one).place for one in scores],
    }
    if options.adapter:
        ways["tuned"] = tuned_places(options.adapter, held + test)
    right = [place for place, _ in held + test]
    marks = {
        name: [
            float(chosen == place)
            for chosen, place in zip(given, right, strict=True)
        ]
        for name, given in ways.items()
    }
    prompt = marks["the prompt"][len(held) :]
    totals = [sum(place == row for place, _ in test) for row in ORDER]
    table = [
        ["cases", str(len(held)), str(len(test)), *map(str, totals)]
        + ["", "", ""]
    ]
    for name, all_marks in marks.items():
        own = all_marks[len(held) :]
        by_place = [
            sum(
                mark
                for mark, (place, _) in zip(own, test, strict=True)
                if place == row
            )
            for row in ORDER
        ]
        gained, lost = better_worse(prompt, own)
        table.append(
            [name]
            + [
                f"{count:.0f}"
                for count in (sum(all_marks[: len(held)]), sum(own))
            ]
            + [f"{count:.0f}" for count in by_place]
            + (
                ["", "", ""]
                if name == "the prompt"
                else [
                    str(gained),
                    str(lost),
                    f"{sign_test(gained, lost):.3f}",
                ]
            )
        )
    print(f"learned from {len(training)} examples")
    print_table(
        ["", "kept back", "test", *ORDER, "gained", "lost", "chance"], table
    )
    if options.adapter:
        gained, lost = better_worse(
            marks["words"][len(held) :], marks["tuned"][len(held) :]
        )
        print(
            f"\ntuned against words: {gained} gained, {lost} lost,"
            f" chance {sign_test(gained, lost):.3f}"
        )
    if options.each:
        shown = "tuned" if options.adapter else "words"
        print()
        print(f"wrong by {shown}:")
        chosen = ways[shown][len(held) :]
        for (place, question), given in zip(test, chosen, strict=True):
            if given != place:
                print(f"  {place} -> {given}  {question}")


def tuned_places(folder: Path, asked: list[tuple[str, str]]) -> list[str]:
    """The place a tuned model chooses for each question."""
    from docqa.examples import Example
    from docqa.tune import check, load_tuned

    questions = [
        Example(question, place, "", "") for place, question in asked
    ]
    return check(load_tuned(folder), questions).places


def compare_placers(options: argparse.Namespace) -> None:
    """Let every way DocQA has decide the place of the same questions, and
    print how many go to the right place, how many to both places instead
    and how many to a wrong one. The questions kept back stand in their
    own column: choices between the ways are made by them."""
    from docqa import placers
    from docqa.where import ORDER, choose

    need_adapter(options.adapter)
    if options.shown < 1:
        sys.exit("docqa: --shown starts at 1")
    test = placed_questions(options.test)
    training, validation = read_training(options)
    held = [(example.place, example.question) for example in validation]
    asked = [question for _, question in held + test]
    # One way after the other, so only one model is in memory at a time.
    chosen_by = {
        way: [
            placers.likeliest(way, scores).place
            for scores in placers.scores_by(
                way,
                options.documents,
                asked,
                training,
                options.model,
                options.adapter,
                options.shown,
            )
        ]
        for way in placers.PLACERS
    }
    ways = {
        "not trained": [
            choose(scores, 0).place
            for scores in placers.base_scores(options.adapter, asked)
        ],
        **chosen_by,
    }
    for one, two in combinations(placers.PLACERS[1:], 2):
        ways[f"{one} + {two}"] = [
            placers.agreed(first, second)
            for first, second in zip(
                chosen_by[one], chosen_by[two], strict=True
            )
        ]
    totals = [sum(place == row for place, _ in test) for row in ORDER]
    table = [
        ["cases", str(len(held)), str(len(test)), "", ""]
        + [str(total) for total in totals]
    ]
    for name, chosen in ways.items():
        kept, own = chosen[: len(held)], chosen[len(held) :]
        did = placers.outcome(test, own)
        table.append(
            [name, str(placers.outcome(held, kept).right)]
            + [str(did.right), str(did.both), str(did.wrong)]
            + [
                str(
                    sum(
                        given == place == row
                        for given, (place, _) in zip(own, test, strict=True)
                    )
                )
                for row in ORDER
            ]
        )
    print(f"learned from {len(training)} examples; prompt: {options.model}")
    print_table(
        ["", "kept back", "right", "both instead", "wrong", *ORDER], table
    )
    marks = {
        name: [
            float(given == place)
            for given, (place, _) in zip(
                chosen[len(held) :], test, strict=True
            )
        ]
        for name, chosen in ways.items()
    }
    # The words are the simplest way that learns: the number to beat.
    print()
    beaten = []
    for name, own_marks in marks.items():
        if name != "words":
            gained, lost = better_worse(marks["words"], own_marks)
            chance = f"{sign_test(gained, lost):.3f}"
            beaten.append([name, str(gained), str(lost), chance])
    print_table(["against words", "gained", "lost", "chance"], beaten)


def tune_placer(options: argparse.Namespace) -> None:
    """Train an adapter for a small model on a file of examples and print,
    after every round, the loss on the examples it learns from and how it
    does on the ones kept back. --save keeps the adapter of the best
    round. The test plays no part here."""
    # Imported here, so nothing else waits for PyTorch.
    from docqa import tune
    from docqa.context import load_generator
    from docqa.where import ORDER

    if options.rank < 1 or options.rounds < 1 or options.rate <= 0:
        sys.exit("docqa: --rank and --rounds start at 1, --rate above 0")
    training, held = read_training(options)
    if not training or not held:
        sys.exit("docqa: too few examples to keep some back")
    generator = load_generator(options.model)

    def cells(checked: tune.Checked) -> list[str]:
        """The loss on the kept-back questions, then the right answers:
        all of them and each place alone."""
        by_place = [
            sum(
                place == example.place == row
                for place, example in zip(checked.places, held, strict=True)
            )
            for row in ORDER
        ]
        return [
            f"{checked.loss:.3f}",
            *map(str, [tune.right(checked, held), *by_place]),
        ]

    totals = [sum(example.place == row for example in held) for row in ORDER]
    rows = [["cases", "", "", str(len(held)), *map(str, totals)]]
    rows.append(["not trained", "", *cells(tune.check(generator, held))])
    generator = tune.add_adapter(generator, options.rank, options.seed)
    model = cast("PeftModel", generator[1])
    part, total = model.get_nb_trainable_parameters()
    print(
        f"{options.model}: training may change {part / 1e6:.2f} million"
        f" weights, beside {(total - part) / 1e6:.0f} million that stay"
    )
    print(f"{len(training)} examples to learn from, {len(held)} kept back")
    best: tune.Checked | None = None
    best_round = 0
    for number, loss in enumerate(
        tune.tune(
            generator, training, options.rate, options.rounds, options.seed
        ),
        start=1,
    ):
        checked = tune.check(generator, held)
        rows.append([f"round {number}", f"{loss:.3f}", *cells(checked)])
        print(
            f"round {number} of {options.rounds}:"
            f" {tune.right(checked, held)} of {len(held)} right",
            file=sys.stderr,
            flush=True,
        )
        if tune.better(checked, best, held):
            best, best_round = checked, number
            if options.save:
                # Only the adapter: False keeps peft from asking the Hub
                # whether the model's own vocabulary was changed.
                model.save_pretrained(
                    str(options.save), save_embedding_layers=False
                )
    print()
    print_table(["", "loss", "kept-back loss", "right", *ORDER], rows)
    print()
    print(f"best on the kept-back questions: round {best_round}")
    if options.save:
        size = (options.save / "adapter_model.safetensors").stat().st_size
        print(f"saved: {options.save}, {size / 1e6:.1f} MB")


# How many of the examples docqa few pretends to have, and how often it
# draws them.
FEW = (15, 30, 60, 120)
DRAWS = 20


def show_few(options: argparse.Namespace) -> None:
    """Pretend there were only a few examples of our own, and print how
    many questions the classifier of words gets right with them alone and
    with --more as well."""
    from docqa.baseline import mean_right

    training, held = split_examples(options)
    more = read_examples(options.more)
    check_more(more, held)
    parts = [
        ("kept back", [(one.place, one.question) for one in held]),
        ("test", placed_questions(options.test)),
    ]
    sizes = [size for size in FEW if size < len(training)]
    rows = [
        [
            str(size),
            *(
                f"{mean_right(training, extra, size, draws, asked):.0f}"
                for _, asked in parts
                for extra in ([], more)
            ),
        ]
        for size, draws in [
            *((size, DRAWS) for size in sizes),
            (len(training), 1),
        ]
    ]
    print(
        f"right answers, the mean of {DRAWS} draws,"
        f" alone and with {len(more)} more"
    )
    head = [
        title
        for name, asked in parts
        for title in (f"{name}, {len(asked)}", "with more")
    ]
    print_table(["own examples", *head], rows)


def teacher_at(url: str) -> tuple[Ask, str]:
    """A way to ask the model a server runs, and the model's name."""
    client, model = open_server(url)
    return (
        lambda prompt, tokens: ask_server(client, model, prompt, tokens),
        model.label,
    )


def examine_teacher(options: argparse.Namespace) -> None:
    """Let the teacher place questions whose places a person knows, and
    print how many it gets right in the part a small model learns from and
    in the part kept back."""
    from docqa.distill import mark
    from docqa.examples import split
    from docqa.where import ORDER

    learning, held = split(read_examples(options.examples))
    asked = learning + held
    ask, name = teacher_at(options.server)
    start = perf_counter()
    try:
        places = mark(ask, [example.question for example in asked])
    except ServerError as error:
        sys.exit(f"docqa: {error}")
    seconds = perf_counter() - start
    given = dict(zip(asked, places, strict=True))
    rows = []
    for part, examples in [
        ("to learn from", learning),
        ("kept back", held),
        ("all", asked),
    ]:
        right = [one for one in examples if given[one] == one.place]
        rows.append(
            [part, str(len(examples)), str(len(right))]
            + [
                f"{sum(one.place == place for one in right)} of"
                f" {sum(one.place == place for one in examples)}"
                for place in ORDER
            ]
        )
    print(f"teacher: {name}, {seconds / len(asked):.2f} s a question")
    print_table(["", "questions", "right", *ORDER], rows)
    if options.each:
        print()
        for example in asked:
            if given[example] != example.place:
                print(
                    f"  {example.place} -> {given[example] or 'none'}  "
                    f"{example.question}"
                )


def write_with_teacher(options: argparse.Namespace) -> None:
    """Let the teacher write new questions for the three places, about
    every subject but those of the questions kept back, and save them all:
    nothing has looked at them yet."""
    from docqa.distill import draft_rows, save_lines, write_drafts
    from docqa.examples import split
    from docqa.where import ORDER

    _, held = split(read_examples(options.examples))
    entries = load_store(store_path(options.documents))
    passages, _ = without_duplicates(stored_passages(entries))
    ask, name = teacher_at(options.server)
    start = perf_counter()
    try:
        drafts = write_drafts(
            ask, name, passages, {example.group for example in held}
        )
    except ServerError as error:
        sys.exit(f"docqa: {error}")
    save_lines(options.out, draft_rows(drafts))
    print(
        f"{name} wrote {len(drafts)} questions in"
        f" {perf_counter() - start:.0f} s"
    )
    counts = [
        str(sum(draft.wanted == place for draft in drafts)) for place in ORDER
    ]
    print_table(["asked for", *ORDER], [["questions", *counts]])
    print(f"saved: {options.out}")


def mark_drafts(options: argparse.Namespace) -> None:
    """Let a model that is not told what each draft was written for give it
    its place, and keep the drafts where the two agree, unless they repeat
    an example or nearly copy a question used for checking."""
    from docqa.distill import (
        COPY,
        DISAGREE,
        KEPT,
        REPEAT,
        decide,
        learned,
        load_drafts,
        mark,
        marked_rows,
        save_lines,
    )
    from docqa.embed import GRANITE, embed_question, load_model
    from docqa.examples import Example, copies_of, split
    from docqa.where import ORDER

    try:
        drafts = load_drafts(options.drafts)
    except OSError as error:
        sys.exit(f"docqa: cannot read {options.drafts}: {error.strerror}")
    except ValueError, KeyError, TypeError:
        sys.exit(f"docqa: {options.drafts} is not a file of drafts")
    examples = read_examples(options.examples)
    _, held = split(examples)
    checking = [question for _, question in placed_questions(options.test)]
    checking += [example.question for example in held]
    ask, name = teacher_at(options.server)
    try:
        places = mark(ask, [draft.question for draft in drafts])
    except ServerError as error:
        sys.exit(f"docqa: {error}")
    # Granite, whatever model search uses: the limits were set with it.
    model = load_model(GRANITE)
    vectors = {
        question: embed_question(model, question)
        for question in dict.fromkeys(
            [draft.question for draft in drafts] + checking
        )
    }
    copies = copies_of(
        [
            Example(draft.question, draft.wanted, draft.group, draft.writer)
            for draft in drafts
        ],
        checking,
        vectors,
    )
    decisions = decide(
        drafts,
        places,
        {example.question.casefold().strip() for example in examples},
        {copy.example.question for copy in copies},
    )
    rows = marked_rows(drafts, places, decisions)
    save_lines(options.drafts, rows)
    save_lines(options.out, learned(rows))
    print(f"marked by {name}")
    table = []
    for decision in (KEPT, REPEAT, DISAGREE, COPY):
        counts = [
            sum(
                draft.wanted == place and decided == decision
                for draft, decided in zip(drafts, decisions, strict=True)
            )
            for place in ORDER
        ]
        table.append([decision, *map(str, counts), str(sum(counts))])
    print_table(["asked for", *ORDER, "all"], table)
    print(f"saved: {options.out}")


def read_pairs(path: Path) -> list[Pair]:
    """The pairs in the file, or one line that says what is wrong."""
    from docqa.pairs import load_pairs

    try:
        return load_pairs(path)
    except OSError as error:
        sys.exit(f"docqa: cannot read {path}: {error.strerror}")
    except ValueError, TypeError:
        sys.exit(f"docqa: {path} is not a file of pairs")


def make_pairs(options: argparse.Namespace) -> list[Pair]:
    """Turn the teacher's drafts about the documents into pairs: leave out
    what nearly copies a question used for checking, find E5's first
    passages for each question, and let the reranker score them all."""
    from docqa.compare import SETTINGS, meaning_index, nearest_allowed
    from docqa.distill import load_drafts
    from docqa.embed import GRANITE, embed_question, load_model
    from docqa.examples import Example, copies_of
    from docqa.pairs import OTHERS, Pair, asked_about
    from docqa.rerank import load_reranker, rerank

    passages = read_store(options.documents)
    numbers = own_names(passages)
    names = {number: name for name, number in numbers.items()}
    asked = asked_about(load_drafts(options.make), numbers)
    checking = [
        case.question for path in options.test for case in read_cases(path)
    ]
    # Granite, whatever model search uses: the limits were set with it.
    model = load_model(GRANITE)
    vectors = {
        question: embed_question(model, question)
        for question in dict.fromkeys([one for one, _ in asked] + checking)
    }
    copies = {
        copy.example.question
        for copy in copies_of(
            [Example(one, "text", name, "") for one, name in asked],
            checking,
            vectors,
        )
    }
    asked = [(one, name) for one, name in asked if one not in copies]
    public = allowed_numbers(passages, READERS["customer"])
    staff = allowed_numbers(passages, READERS["staff"])
    meaning = meaning_index(SETTINGS["e5"], passages, options.documents)
    reranker = load_reranker()
    pairs = []
    for count, (question, name) in enumerate(asked, start=1):
        own = numbers[name]
        near = nearest_allowed(
            meaning,
            embed_question(meaning.model, question),
            public if own in public else staff,
            OTHERS,
        )
        found = [own, *(one for one in near if one != own and one in names)]
        scored = {
            number: round(score, 3)
            for number, score in rerank(
                reranker,
                question,
                [(one, passages[one - 1]) for one in found],
            )
        }
        # E5's order stays: the first ones look the most like an answer.
        others = {names[one]: scored[one] for one in found[1:]}
        pairs.append(Pair(question, name, scored[own], others))
        if count % 100 == 0:
            print(f"scored {count} questions", file=sys.stderr, flush=True)
    print(f"{len(copies)} drafts nearly copy a question used for checking")
    return pairs


def show_pairs(options: argparse.Namespace) -> None:
    """Print what the second look finds in a file of pairs. --make writes
    the file first, from the teacher's drafts."""
    from docqa.pairs import also_right, save_pairs, second_look

    if options.make:
        save_pairs(options.pairs, make_pairs(options))
        print(f"saved: {options.pairs}")
    pairs = read_pairs(options.pairs)
    kept = second_look(pairs)
    kept_questions = {pair.question for pair in kept}
    shared = [pair for pair in kept if also_right(pair)]
    print_table(
        ["", "questions"],
        [
            ["pairs", str(len(pairs))],
            [
                "their own passage does not answer",
                str(len(pairs) - len(kept)),
            ],
            ["left to learn from", str(len(kept))],
            ["of these, answered by another passage too", str(len(shared))],
        ],
    )
    if not options.each:
        return
    print()
    for pair in pairs:
        best = max(pair.others, key=lambda name: pair.others[name])
        if pair.question not in kept_questions:
            verdict = "left out"
        elif also_right(pair):
            verdict = "shared"
        else:
            continue
        print(f"{verdict}: {pair.question}")
        print(f"  {pair.score:.3f}  {pair.passage}")
        print(f"  {pair.others[best]:.3f}  {best}")


# The columns of docqa tune-search and docqa tune-reranker.
TUNED_COLUMNS = ["", "loss", "found", "MRR", "higher", "lower", "chance"]


def tuned_row(
    name: str,
    loss: str,
    scores: SettingScores,
    before: SettingScores | None,
    new: list[int],
) -> list[str]:
    """One line of the table: how many cases found their passage in the
    first three, MRR, and against the line before the training, how many
    cases have it higher and lower and the chance of a split that uneven.
    The last column counts the found cases among the new ones, whose
    passages have no question to learn from."""
    from docqa.compare import better_worse, sign_test

    cells = ["", "", ""]
    if before:
        higher, lower = better_worse(
            before.case_reciprocal, scores.case_reciprocal
        )
        cells = [str(higher), str(lower), f"{sign_test(higher, lower):.3f}"]
    found_new = sum(scores.case_recall[number] > 0 for number in new)
    return [
        name,
        loss,
        str(scores.found),
        f"{scores.mrr:.3f}",
        *cells,
        str(found_new),
    ]


def new_cases(
    cases: list[Case], passages: list[Passage], pairs: list[Pair]
) -> list[int]:
    """The cases whose labelled passages have no question among the
    pairs: what the training did for them, it did not learn by heart."""
    learned = {pair.passage for pair in pairs}
    names = {number: name for name, number in own_names(passages).items()}
    numbers = {
        id(passage): place for place, passage in enumerate(passages, 1)
    }
    return [
        place
        for place, case in enumerate(cases)
        if not any(
            names.get(numbers[id(passage)], "") in learned
            for passage in labelled(passages, case)
        )
    ]


def check_training(options: argparse.Namespace) -> None:
    """The limits both training commands share."""
    if options.rounds < 1 or options.seeds < 1 or options.rate <= 0:
        sys.exit("docqa: --rounds and --seeds start at 1, --rate above 0")


def tune_search_model(options: argparse.Namespace) -> None:
    """Train an embedding model on the pairs, once for each seed, and
    print how search finds the cases before and after each round. The last
    line asks the trained model for the question alone and keeps the
    passages' old vectors. --save keeps the last seed's model."""
    from docqa import tune_search
    from docqa.compare import (
        SETTINGS,
        MeaningIndex,
        allowed_by_reader,
        meaning_index,
        nearest_allowed,
        score_setting,
    )
    from docqa.embed import embed, embed_question, load_model, passage_text

    check_training(options)
    pairs = read_pairs(options.pairs)
    cases = [case for path in options.cases for case in read_cases(path)]
    passages = read_store(options.documents)
    allowed = allowed_by_reader(passages)
    setting = replace(SETTINGS["e5"], model=options.model)
    # The vectors made before the training, for the last line, too.
    meaning = meaning_index(setting, passages, options.documents)
    texts = [passage_text(text) for text in meaning.texts]

    def nearest(pair: Pair) -> str:
        """Of the chunks of the pair's passage, the one the model puts
        nearest to the question: search will compare the two."""
        number = numbers[pair.passage]
        asked = embed_question(meaning.model, pair.question)
        return max(
            (
                (
                    sum(
                        one * two
                        for one, two in zip(asked, vector, strict=True)
                    ),
                    text,
                )
                for text, vector, parent in zip(
                    texts, meaning.vectors, meaning.parents, strict=True
                )
                if parent == number
            )
        )[1]

    def searched(index: MeaningIndex) -> SettingScores:
        """The scores of a search with the model as it is now."""
        lists = [
            [
                passages[number - 1]
                for number in nearest_allowed(
                    index,
                    embed_question(index.model, case.question),
                    allowed[case.reader],
                    RANK_DEPTH,
                )
            ]
            for case in cases
        ]
        return score_setting("", cases, lists, len(index.vectors))

    numbers = own_names(passages)
    learned = tune_search.lessons(
        pairs, [nearest(pair) for pair in pairs], not options.unchecked
    )
    new = new_cases(cases, passages, pairs)
    print(
        f"{options.model}: {len(learned)} questions to learn from,"
        f" {len(cases)} cases, {len(new)} about a new passage"
    )
    before = searched(meaning)
    rows = [tuned_row("not trained", "", before, None, new)]
    for seed in range(options.seeds):
        model = load_model(options.model)
        # On the processor: macOS stops a program that trains on the chip's
        # graphics part while the screen needs it.
        model.to("cpu")
        start = perf_counter()
        for number, loss in enumerate(
            tune_search.tune_embedding(
                model,
                learned,
                options.rate,
                options.rounds,
                options.scale,
                seed,
            ),
            start=1,
        ):
            seconds = perf_counter() - start
            index = MeaningIndex(
                model, meaning.texts, embed(model, texts), meaning.parents, 0
            )
            scores = searched(index)
            rows.append(
                tuned_row(
                    f"seed {seed}, round {number}",
                    f"{loss:.3f}",
                    scores,
                    before,
                    new,
                )
            )
            print(
                f"seed {seed}, round {number}: {scores.found} found,"
                f" {seconds:.0f} s",
                file=sys.stderr,
                flush=True,
            )
            start = perf_counter()
    index.vectors = meaning.vectors
    rows.append(
        tuned_row("old passage vectors", "", searched(index), before, new)
    )
    print()
    print_table([*TUNED_COLUMNS, f"new, {len(new)}"], rows)
    if options.save:
        model.save_pretrained(str(options.save))
        print(f"saved: {options.save}")


def tune_reranker_model(options: argparse.Namespace) -> None:
    """Train a small reranker on the pairs, once for each seed, and print
    how the cases rank before and after each round, beside E5 alone and
    the reranker DocQA uses. The last column counts the passages that
    answer a question beside its own and still score over a half. --save
    keeps the last seed's model."""
    import torch

    from docqa import tune_search
    from docqa.compare import (
        SETTINGS,
        meaning_lists,
        reranked_lists,
        score_setting,
    )
    from docqa.embed import passage_text
    from docqa.pairs import ALSO_RIGHT, also_right, second_look
    from docqa.rerank import RERANK_DEPTH, load_reranker

    check_training(options)
    pairs = read_pairs(options.pairs)
    cases = [case for path in options.cases for case in read_cases(path)]
    passages = read_store(options.documents)
    texts = {
        name: passage_text(passages[number - 1])
        for name, number in own_names(passages).items()
    }

    def scored(numbers: list[list[int]]) -> SettingScores:
        return score_setting(
            "",
            cases,
            [[passages[one - 1] for one in found] for found in numbers],
            0,
        )

    first, _ = meaning_lists(
        SETTINGS["e5"], cases, passages, options.documents, RERANK_DEPTH
    )
    big, _ = reranked_lists(
        SETTINGS["rerank"], cases, passages, options.documents
    )

    def reranked(model: CrossEncoder) -> SettingScores:
        """The scores of E5's first passages in the model's order. All
        pairs go in at once, so the model can read texts of a similar
        length together."""
        points = iter(
            model.predict(
                [
                    (case.question, passage_text(passages[number - 1]))
                    for case, found in zip(cases, first, strict=True)
                    for number in found
                ]
            )
        )
        lists = []
        for found in first:
            # On a tie, E5's order stays.
            order = sorted(
                [(number, float(next(points))) for number in found],
                key=lambda pair: -pair[1],
            )
            lists.append([number for number, _ in order[:RANK_DEPTH]])
        return scored(lists)

    shared = [
        (pair.question, texts[name])
        for pair in second_look(pairs)
        for name in sorted(also_right(pair))
    ]

    def still_right(model: CrossEncoder) -> str:
        """How many of the passages that answer a question beside its own
        the model still gives more than half. MRR does not see them."""
        points = model.predict(shared, activation_fn=torch.nn.Sigmoid())
        return str(sum(float(point) > ALSO_RIGHT for point in points))

    lines = tune_search.reranker_lines(
        pairs, texts, options.by, not options.unchecked
    )
    new = new_cases(cases, passages, pairs)
    print(
        f"{options.model}: {len(lines)} lines to learn from, by"
        f" {options.by}, {len(cases)} cases, {len(new)} about a new passage"
    )
    for seed in range(options.seeds):
        model = load_reranker(options.model, device="cpu")
        if seed == 0:
            before = reranked(model)
            alone = scored([found[:RANK_DEPTH] for found in first])
            rows = [
                [*tuned_row("E5 alone", "", alone, before, new), ""],
                [
                    *tuned_row(
                        "DocQA's reranker", "", scored(big), before, new
                    ),
                    str(len(shared)),
                ],
                [
                    *tuned_row("not trained", "", before, None, new),
                    still_right(model),
                ],
            ]
        start = perf_counter()
        for number, loss in enumerate(
            tune_search.tune_reranker(
                model, lines, options.rate, options.rounds, seed
            ),
            start=1,
        ):
            took = perf_counter() - start
            scores = reranked(model)
            rows.append(
                [
                    *tuned_row(
                        f"seed {seed}, round {number}",
                        f"{loss:.3f}",
                        scores,
                        before,
                        new,
                    ),
                    still_right(model),
                ]
            )
            print(
                f"seed {seed}, round {number}: {scores.found} found,"
                f" {took:.0f} s",
                file=sys.stderr,
                flush=True,
            )
            start = perf_counter()
    print()
    print_table(
        [*TUNED_COLUMNS, f"new, {len(new)}", f"also right, {len(shared)}"],
        rows,
    )
    if options.save:
        model.save_pretrained(str(options.save))
        print(f"saved: {options.save}")


def one_line(result: Result) -> str:
    """A result's rows on one line, or its error."""
    if result.error:
        return f"error: {result.error}"
    return "; ".join(result_text(result).splitlines()[1:]) or "no rows"


def main() -> None:
    """Run the command, and end with one line when --offline stopped it."""
    try:
        run_command()
    except OfflineError as error:
        sys.exit(f"docqa: {error}")


def run_command() -> None:
    parser = argparse.ArgumentParser(
        prog="docqa",
        description="Answer questions from a set of documents.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="keep every connection on this computer: no hosted model, no "
        "download, no check for newer files; write it before the command",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser(
        "ingest",
        help="cut every Markdown, HTML and PDF file into passages",
    )
    ingest.add_argument("folder", type=Path, help="the documents' folder")
    convert = commands.add_parser(
        "convert", help="print the Markdown that ingest makes of one file"
    )
    convert.add_argument(
        "file", type=Path, help="a Markdown, HTML or PDF file"
    )
    embed_command = commands.add_parser(
        "embed", help="print the vector the embedding model makes of a text"
    )
    embed_command.add_argument("text", help="the text, in quotes")
    model_help = "the embedding model's name (default: DocQA's model)"
    embed_command.add_argument("--model", help=model_help)
    embed_command.add_argument(
        "--question",
        action="store_true",
        help="embed the text as a question, not as a passage",
    )
    for name, text in [
        ("search", "show the passages a question finds"),
        ("ask", "answer a question from the documents, with sources"),
    ]:
        command = commands.add_parser(name, help=text)
        command.add_argument("question", help="the question, in quotes")
        command.add_argument(
            "--documents",
            type=Path,
            default=Path("../documents"),
            help="the documents' folder (default: ../documents)",
        )
        command.add_argument(
            "--meaning",
            action="store_true",
            help="find passages by meaning, with the embedding model",
        )
        command.add_argument(
            "--database",
            action="store_true",
            help="find passages by meaning in PostgreSQL; run docqa db first",
        )
        command.add_argument(
            "--bm25",
            action="store_true",
            help="find passages by BM25: shared words, rare ones counting "
            "for more",
        )
        command.add_argument(
            "--hybrid",
            action="store_true",
            help="find passages by meaning and by BM25, and merge the two "
            "lists by place",
        )
        command.add_argument(
            "--rerank",
            action="store_true",
            help=f"find passages by meaning, then sort the first "
            f"{RERANK_DEPTH} again with the reranker",
        )
        command.add_argument(
            "--change",
            choices=CHANGES,
            help=f"let {REWRITER} change the question before the search: "
            "rewrite it, ask it three more ways, or write a hypothetical "
            "answer; then search as --rerank does",
        )
        command.add_argument(
            "--decompose",
            action="store_true",
            help=f"let {SPLITTER} split the question into the smaller "
            "questions it holds, and search each as --rerank does",
        )
        command.add_argument(
            "--steps",
            action="store_true",
            help=f"search as --rerank does, then let {SPLITTER} read what "
            "was found and write one more search",
        )
        command.add_argument(
            "--tool",
            choices=STARTS,
            help=f"give the model the search as a tool: it decides whether "
            f"to search, what for, and when it has enough (at most "
            f"{MOST_SEARCHES} searches, each as --rerank does); forced: "
            "the first call must search; first: DocQA searches your words "
            f"first. search and ask --local ask {CHOOSER}",
        )
        command.add_argument(
            "--cut",
            action="store_true",
            help=f"with --rerank or --change: keep at most {MOST} passages, "
            f"each scoring at least {SHARE:g} of the best and at least "
            f"{FLOOR:g}, and none when the best scores below that",
        )
        command.add_argument(
            "--route",
            action="store_true",
            help=f"let {ROUTER} send the question to one part of the "
            f"documents first, and search only there; it searches every "
            f"part when it names none or is less than {SURE:g} sure",
        )
        command.add_argument(
            "--reader",
            choices=sorted(READERS),
            default="customer",
            help="who is asking (default: customer, who sees public "
            "passages only)",
        )
        command.add_argument(
            "--source",
            action="append",
            help="only passages from this file; give it again for more",
        )
        command.add_argument("--model", help=model_help)
        command.add_argument(
            "--history",
            type=Path,
            help=f"a chat file: let {REWRITER} rewrite the question from "
            f"the last {TURNS} turns in it, so that it stands alone, then "
            "search for that; ask adds the question and its answer to the "
            "file",
        )
        if name == "search":
            command.add_argument(
                "--top",
                type=int,
                default=3,
                help="how many passages to show (default: 3, the number "
                "ask reads)",
            )
        if name == "ask":
            command.add_argument(
                "--local",
                action="store_true",
                help=f"answer with {LOCAL_MODEL} on this computer",
            )
            command.add_argument(
                "--server",
                metavar="URL",
                help=f"answer with the model an inference server runs, such "
                f"as llama.cpp's at {SERVER}",
            )
            command.add_argument(
                "--check",
                action="store_true",
                help="ask for each fact's exact words, check them against "
                "the passages, and keep only the claims they support",
            )
            command.add_argument(
                "--order",
                choices=sorted(ORDERS),
                default="first",
                help="the order the model reads the passages in: the best "
                "first (the default), last, or in the middle",
            )
            command.add_argument(
                "--compress",
                action="store_true",
                help=f"with --rerank: cut each passage down to its "
                f"sentences the reranker scores {KEEP:g} or more, each "
                "with the sentence after it, before the model reads it",
            )
            command.add_argument(
                "--decline",
                action="store_true",
                help=f"with --rerank: say which kind of I don't know it "
                f"is: ask no model when the best passage scores under "
                f"{FLOOR:g}, and show a passage's own words when the "
                f"model declines but the best passage scores {LIKELY:g} "
                "or more",
            )
            command.add_argument(
                "--tables",
                action="store_true",
                help="decide first, by --placer, whether the answer is in "
                "the text, in the shop's tables or in both, and search, "
                "query or do both. Only staff may query the tables",
            )
            command.add_argument(
                "--placer",
                nargs="+",
                choices=PLACERS,
                default=[WORDS],
                help="with --tables: who decides where the answer is: a "
                "prompt, the prompt with the labelled questions most like "
                "this one, the classifier of words, or the model docqa "
                "tune has trained. With two of them, DocQA looks in both "
                f"places when they differ (default: {WORDS})",
            )
            command.add_argument(
                "--placer-model",
                default=PLACER,
                help="the model that reads the prompt of --placer, by its "
                f"Hugging Face name (default: {PLACER})",
            )
            command.add_argument(
                "--today",
                type=date.fromisoformat,
                default=date.today(),
                help="with --tables: the day the question is asked on, as "
                "2026-12-01 (default: today)",
            )
            command.add_argument(
                "--provider",
                choices=PROVIDERS,
                help="with --tables, without --local: the hosted model's "
                "provider that writes the query and the answer: "
                + ", ".join(PROVIDERS)
                + " (default: anthropic); the place is still chosen on this "
                "computer",
            )
            command.add_argument(
                "--newest",
                action="store_true",
                help=f"with --rerank: look for sentences that contradict "
                f"each other in the first {DEPTH} passages, drop the older "
                "passage of each clash, then read the first 3 left",
            )
    eval_command = commands.add_parser(
        "eval",
        help="measure search and the answers apart, on a file of cases",
    )
    eval_command.add_argument("cases", type=Path, help="the cases' JSON file")
    eval_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    eval_command.add_argument(
        "--search-only",
        action="store_true",
        help="check search alone: no model, no cost",
    )
    eval_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {LOCAL_MODEL} on this computer",
    )
    eval_command.add_argument(
        "--model",
        help=f"with --local, the open-weight model that answers, by its "
        f"Hugging Face name (default: {LOCAL_MODEL})",
    )
    eval_command.add_argument(
        "--ranks",
        action="store_true",
        help=f"print where each case's passage ranks in the first "
        f"{RANK_DEPTH}, then recall, precision, nDCG and MRR",
    )
    eval_command.add_argument(
        "--rerank",
        action="store_true",
        help=f"sort the first {RERANK_DEPTH} passages search finds again "
        "with the reranker",
    )
    eval_command.add_argument(
        "--answers",
        action="store_true",
        help="print both answers under each case",
    )
    eval_command.add_argument(
        "--save",
        type=Path,
        metavar="FILE",
        help="with --local or --server, write the model's name and each "
        "case's results to FILE, for docqa swap",
    )
    eval_command.add_argument(
        "--server",
        metavar="URL",
        help=f"answer with the model an inference server runs, such as "
        f"llama.cpp's at {SERVER}",
    )
    eval_command.add_argument(
        "--bits",
        type=int,
        choices=[16, 8, 4],
        default=16,
        help="with --local, round the model's weights to 8 or 4 bits before "
        "it answers (default: 16, as published)",
    )
    eval_command.add_argument(
        "--group",
        type=int,
        default=GROUP,
        help=f"with --bits, how many weights share one scale; 0 gives each "
        f"row of a layer one scale (default: {GROUP})",
    )
    swap_command = commands.add_parser(
        "swap",
        help="compare two models' saved runs of docqa eval, case by case",
    )
    swap_command.add_argument(
        "first", type=Path, help="the run of the model in use now"
    )
    swap_command.add_argument(
        "second", type=Path, help="the run of the model that might replace it"
    )
    quantise_command = commands.add_parser(
        "quantise",
        help="show what 8 and 4 bits do to a local model's memory and "
        "weights",
    )
    quantise_command.add_argument(
        "--model",
        help=f"the open-weight model, by its Hugging Face name (default: "
        f"{LOCAL_MODEL})",
    )
    quantise_command.add_argument(
        "--group",
        type=int,
        default=GROUP,
        help=f"how many weights share one scale (default: {GROUP})",
    )
    teach_command = commands.add_parser(
        "teach",
        help="fine-tune a small open model on facts from the documents, "
        "and see what that changes and what it does not",
    )
    teach_command.add_argument(
        "facts", type=Path, help="the facts to teach and to leave out"
    )
    teach_command.add_argument(
        "--model",
        help="the open-weight model to train, by its Hugging Face name "
        "(default: Qwen/Qwen3-0.6B)",
    )
    teach_command.add_argument(
        "--rounds",
        type=int,
        default=5,
        help="how often the model sees every example (default: 5)",
    )
    teach_command.add_argument(
        "--layers",
        type=int,
        default=8,
        help="how many of the model's last layers training may change; "
        "fewer need less memory (default: 8)",
    )
    teach_command.add_argument(
        "--passages",
        action="store_true",
        help="put the passage that answers it into every training question",
    )
    teach_command.add_argument(
        "--found",
        type=int,
        default=0,
        metavar="N",
        help="wherever a prompt has the right passage, put the first N "
        "passages DocQA's search finds there instead",
    )
    teach_command.add_argument(
        "--each",
        action="store_true",
        help="print the trained model's answers, too",
    )
    teach_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    fit_command = commands.add_parser(
        "fit",
        help="work out whether a model and its users' conversations fit in "
        "the free memory, before downloading it",
    )
    fit_command.add_argument(
        "--model",
        help=f"the open-weight model, by its Hugging Face name (default: "
        f"{LOCAL_MODEL})",
    )
    fit_command.add_argument(
        "--free",
        type=float,
        required=True,
        help="the memory the model may use, in GB",
    )
    fit_command.add_argument(
        "--users",
        type=int,
        default=1,
        help="how many conversations at the same moment (default: 1)",
    )
    fit_command.add_argument(
        "--tokens",
        type=int,
        default=USER_TOKENS,
        help=f"the tokens in each, question, passages and answer together "
        f"(default: {USER_TOKENS})",
    )
    fit_command.add_argument(
        "--bits",
        type=int,
        choices=(16, 8, 4),
        default=16,
        help="how many bits each weight takes (default: 16)",
    )
    fit_command.add_argument(
        "--group",
        type=int,
        default=GROUP,
        help=f"how many weights share one scale (default: {GROUP})",
    )
    speed_command = commands.add_parser(
        "speed",
        help="time a local model answering for one user and for several at "
        "once",
    )
    speed_command.add_argument(
        "--model",
        help=f"the open-weight model, by its Hugging Face name (default: "
        f"{LOCAL_MODEL})",
    )
    speed_command.add_argument(
        "--users",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="how many users at once, one run each (default: 1 2 4 8)",
    )
    speed_command.add_argument(
        "--tokens",
        type=int,
        default=40,
        help="the tokens written for each user (default: 40)",
    )
    speed_command.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        help="where the model runs: the processor, a Mac's graphics part or "
        "an NVIDIA card (default: the graphics part when PyTorch finds one)",
    )
    speed_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the folder the passages come from (default: ../documents)",
    )
    speed_command.add_argument(
        "--server",
        metavar="URL",
        help=f"time the model an inference server runs instead, one user at "
        f"a time, such as llama.cpp's at {SERVER}",
    )
    load_command = commands.add_parser(
        "load",
        help="send an inference server many users' questions, a moment "
        "apart, and time what each user waits for",
    )
    load_command.add_argument(
        "--server",
        metavar="URL",
        default=SERVER,
        help=f"where the server listens (default: {SERVER})",
    )
    load_command.add_argument(
        "--users",
        type=int,
        default=20,
        help="how many users ask one question each (default: 20)",
    )
    load_command.add_argument(
        "--every",
        type=float,
        default=0.5,
        metavar="SECONDS",
        help="the time between one user and the next (default: 0.5)",
    )
    load_command.add_argument(
        "--each", action="store_true", help="print every user's times too"
    )
    load_command.add_argument(
        "--cases",
        type=Path,
        default=Path("../evals/questions.json"),
        help="the questions' JSON file (default: ../evals/questions.json)",
    )
    load_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the folder the passages come from (default: ../documents)",
    )
    vectors_command = commands.add_parser(
        "vectors",
        help=f"check that an inference server gives the same vectors as "
        f"PyTorch for {QWEN3}",
    )
    vectors_command.add_argument(
        "cases", type=Path, help="the cases' JSON file"
    )
    vectors_command.add_argument(
        "--server",
        metavar="URL",
        default=SERVER,
        help=f"where the server listens (default: {SERVER})",
    )
    vectors_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    models_command = commands.add_parser(
        "models",
        help="list every open-weight model DocQA downloads, with its role, "
        "licence and size, and stop on a licence nobody reviewed",
    )
    models_command.add_argument(
        "--hub",
        action="store_true",
        help="also ask Hugging Face for each model's licence and size, and "
        "stop where they differ from the list",
    )
    ready_command = commands.add_parser(
        "ready",
        help="show which models DocQA needs to work with no internet, and "
        "stop when one is not on this computer",
    )
    ready_command.add_argument(
        "--server",
        metavar="URL",
        help=f"answer with the model an inference server runs, such as "
        f"llama.cpp's at {SERVER}, instead of --local's",
    )
    cost_command = commands.add_parser(
        "cost",
        help="what a month of questions costs on each hosted model and on "
        "your own server, and from how many yours costs less",
    )
    cost_command.add_argument(
        "--questions",
        type=int,
        required=True,
        help="how many questions a month",
    )
    computer = cost_command.add_mutually_exclusive_group(required=True)
    computer.add_argument(
        "--computer",
        type=float,
        metavar="DOLLARS",
        help="the price of the computer you buy",
    )
    computer.add_argument(
        "--rent",
        type=float,
        metavar="DOLLARS",
        help="the price of an hour of a computer you rent",
    )
    for option, usual, unit, text in [
        ("--months", 36, "MONTHS", "how long a bought computer serves"),
        ("--watts", 0, "WATTS", "what the computer draws"),
        ("--kwh", 0, "DOLLARS", "the price of a kilowatt-hour"),
        ("--hours", 0, "HOURS", "a person's hours on it in a month"),
        ("--hour-price", 0, "DOLLARS", "what an hour of that person costs"),
        ("--read", READ, "TOKENS", "tokens the model reads a question"),
        ("--written", WRITTEN, "TOKENS", "tokens it writes an answer"),
        ("--speed", SPEED, "TOKENS", "tokens a second your server writes"),
    ]:
        cost_command.add_argument(
            option,
            type=int if option == "--months" else float,
            default=usual,
            metavar=unit,
            help=f"{text} (default: {usual})",
        )
    compare_command = commands.add_parser(
        "compare",
        help="search a file of cases with several settings and compare "
        "their scores",
    )
    compare_command.add_argument(
        "files",
        type=Path,
        nargs="*",
        help="the cases' JSON files, searched as one set",
    )
    compare_command.add_argument(
        "--setting",
        action="append",
        help="a setting to run, repeatable; the first is the one the others "
        f"are compared with (default: {', '.join(DEFAULT)})",
    )
    compare_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    compare_command.add_argument(
        "--changed",
        action="store_true",
        help="name the cases whose recall@3 changed",
    )
    compare_command.add_argument(
        "--list",
        action="store_true",
        help="list the settings and what each one does",
    )
    compare_command.add_argument(
        "--save",
        type=Path,
        metavar="FILE",
        help="write the first setting's scores and each case's recall@3 to "
        "FILE, for docqa gate",
    )
    gate_command = commands.add_parser(
        "gate",
        help="hold the scores of a change against the base's scores and the "
        "pass thresholds; fail when one is not met",
    )
    gate_command.add_argument(
        "base",
        type=Path,
        help="the scores of the code the change starts from: a file docqa "
        "compare --save wrote, or a run of docqa calibrate",
    )
    gate_command.add_argument(
        "head", type=Path, help="the scores of the change, of the same kind"
    )
    gate_command.add_argument(
        "--thresholds",
        type=Path,
        default=Path("../evals/thresholds.toml"),
        help="the pass thresholds (default: ../evals/thresholds.toml)",
    )
    gate_command.add_argument(
        "--markdown",
        type=Path,
        metavar="FILE",
        help="also write the result as Markdown to FILE, for a comment on "
        "the pull request",
    )
    cutoffs_command = commands.add_parser(
        "cutoffs",
        help="rerank the cases and the questions with no answer, and "
        "print what each relevance cut-off keeps",
    )
    cutoffs_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="the cases' JSON files you tune on, searched as one set",
    )
    cutoffs_command.add_argument(
        "--no-answer",
        type=Path,
        default=Path("../evals/no_answer.json"),
        help="the questions the documents do not answer (default: "
        "../evals/no_answer.json)",
    )
    cutoffs_command.add_argument(
        "--most",
        type=int,
        default=MOST,
        help=f"the most passages to keep (default: {MOST})",
    )
    cutoffs_command.add_argument(
        "--share",
        type=float,
        default=SHARE,
        help="keep a passage only if it scores at least this share of the "
        f"best score (default: {SHARE:g})",
    )
    cutoffs_command.add_argument(
        "--floor",
        type=float,
        default=FLOOR,
        help="the floor whose answered cases left with nothing are named "
        f"(default: {FLOOR:g}, DocQA's own)",
    )
    cutoffs_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    searches_command = commands.add_parser(
        "searches",
        help=f"give {CHOOSER} the search as a tool for every question in "
        "the files, and count how often it searched",
    )
    searches_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="JSON files of questions: cases, questions with no answer, "
        "messages that need no search",
    )
    searches_command.add_argument(
        "--tool",
        choices=STARTS,
        default="auto",
        help="auto: the model decides from the first call; forced: the "
        "first call must search; first: DocQA searches the question first "
        "(default: auto)",
    )
    searches_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    answers_command = commands.add_parser(
        "answers",
        help="answer the questions in the files with each prompt, and "
        "count the right answers and the ones that say I don't know",
    )
    answers_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="JSON files of questions: cases with patterns, and questions "
        "with no answer",
    )
    answers_command.add_argument(
        "--prompt",
        action="append",
        choices=list(PROMPTS),
        help="a prompt to answer with; give it again for more (default: "
        "every prompt)",
    )
    answers_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {CHOOSER} on this computer, not Claude",
    )
    answers_command.add_argument(
        "--answers",
        action="store_true",
        help="print every answer, one line each",
    )
    answers_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    grade_command = commands.add_parser(
        "grade",
        help="answer the questions in a file of cases, and grade each new "
        "answer by hand: correct, faithful, complete, relevant",
    )
    quality_command = commands.add_parser(
        "quality",
        help="count the answers that pass each criterion, and how often "
        "the checks in code agree with the grades",
    )
    judge_command = commands.add_parser(
        "judge",
        help="have a model grade each answer with the rubric, and count "
        "how often it agrees with the person's grades",
    )
    faithful_command = commands.add_parser(
        "faithful",
        help="split each answer into claims, check each claim against the "
        "passages sent, and count how often that agrees with the grades",
    )
    calibrate_command = commands.add_parser(
        "calibrate",
        help="put the judge beside the labels on part of the answers, with "
        "kappa per criterion, and say which criteria it may grade",
    )
    for command in (judge_command, faithful_command, calibrate_command):
        command.add_argument(
            "--hosted",
            action="store_true",
            help=f"ask a hosted model through its provider's API, not "
            f"{JUDGE} on this computer",
        )
        command.add_argument(
            "--provider",
            choices=PROVIDERS,
            help="the hosted model's provider, with --hosted: "
            + ", ".join(f"{name} ({model})" for name, model in HOSTED.items())
            + " (default: anthropic)",
        )
        command.add_argument(
            "--judge",
            metavar="MODEL",
            help=f"the local model, a Hugging Face id (default: {JUDGE})",
        )
        command.add_argument(
            "--differ",
            action="store_true",
            help="list the questions where the model and the person differ",
        )
    judge_command.add_argument(
        "--style",
        choices=STYLES,
        action="append",
        help="how the judge is asked; give it more than once to compare "
        "(default: examples)",
    )
    for command in (
        grade_command,
        quality_command,
        judge_command,
        faithful_command,
        calibrate_command,
    ):
        command.add_argument(
            "files",
            type=Path,
            nargs=1,
            metavar="file",
            help="a JSON file of cases with points",
        )
        command.add_argument(
            "--grades",
            type=Path,
            required=True,
            help="the JSON file the gradings are kept in",
        )
        command.add_argument(
            "--prompt",
            choices=[name for name in PROMPTS if name != "tool"],
            default="docqa",
            help="the prompt to answer with (default: docqa)",
        )
        command.add_argument(
            "--local",
            action="store_true",
            help=f"answer with {CHOOSER} on this computer, not Claude",
        )
        command.add_argument(
            "--documents",
            type=Path,
            default=Path("../documents"),
            help="the documents' folder (default: ../documents)",
        )
    judge_command.add_argument(
        "--save",
        type=Path,
        help="write the judge's grades to this file, in the same form as a "
        "person's gradings",
    )
    calibrate_command.add_argument(
        "--tokens",
        action="store_true",
        help="count the tokens the judge is sent and gives back, to work "
        "out what a run would cost on a hosted model",
    )
    calibrate_command.add_argument(
        "--graders",
        type=Path,
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="two graders' files of gradings: their kappa on the same "
        "answers is printed beside the judge's",
    )
    calibrate_command.add_argument(
        "--style",
        choices=["bare", "examples", "calibrated"],
        default="calibrated",
        help="how the judge is asked (default: calibrated, the rules "
        "docqa calibrate changed)",
    )
    calibrate_command.add_argument(
        "--part",
        choices=PART_NAMES,
        default="all",
        help="the answers to count: all, the half to tune the judge on, or "
        "the half to check it on (default: all)",
    )
    calibrate_command.add_argument(
        "--seed",
        type=int,
        default=1,
        help="the seed that splits the answers into the two halves "
        "(default: 1)",
    )
    calibrate_command.add_argument(
        "--versions",
        type=Path,
        help="write every part this run depends on, with its fingerprint, "
        "and the settings to this file",
    )
    calibrate_command.add_argument(
        "--runs",
        type=Path,
        help="keep this run, with its scores, its version and every "
        "answer's grades, in this folder of runs",
    )
    calibrate_command.add_argument(
        "--note",
        default="",
        help="why this run was made, kept with it in the folder of runs",
    )
    calibrate_command.add_argument(
        "--again",
        type=int,
        metavar="N",
        help="ask the local judge again: it samples its replies with the "
        "model's own settings and seed N, instead of always taking its "
        "likeliest next word; each N is one more try, saved apart",
    )
    calibrate_command.add_argument(
        "--min-kappa",
        type=float,
        default=MIN_KAPPA,
        help=f"the kappa from which the judge grades a criterion "
        f"(default: {MIN_KAPPA})",
    )
    grade_command.add_argument(
        "--sample",
        type=int,
        help="grade only this many answers, picked at random: everyone who "
        "grades with the same --sample and --seed gets the same answers",
    )
    grade_command.add_argument(
        "--seed",
        type=int,
        default=1,
        help="the seed that picks the sample (default: 1)",
    )
    versions_command = commands.add_parser(
        "versions",
        help="show the parts of one file of versions, or which parts of two "
        "files differ",
    )
    versions_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="one or two files that docqa calibrate --versions wrote",
    )
    runs_command = commands.add_parser(
        "runs",
        help="list the runs kept in a folder of runs, or compare two of "
        "them part by part, score by score and answer by answer",
    )
    runs_command.add_argument(
        "folder", type=Path, help="the folder docqa calibrate --runs kept"
    )
    runs_command.add_argument(
        "numbers",
        type=int,
        nargs="*",
        metavar="run",
        help="two run numbers to compare, the older first",
    )
    runs_command.add_argument(
        "--criterion",
        choices=[*QUALITY_NAMES, ALL_FOUR],
        help="list only this criterion's answers that moved",
    )
    agree_command = commands.add_parser(
        "agree",
        help="put two graders' files side by side, and count how often "
        "they agree on each criterion, beyond chance too",
    )
    agree_command.add_argument(
        "first", type=Path, help="the first grader's file of gradings"
    )
    agree_command.add_argument(
        "second", type=Path, help="the second grader's file of gradings"
    )
    agree_command.add_argument(
        "--differ",
        action="store_true",
        help="list every answer the two graded differently, with the notes",
    )
    quality_command.add_argument(
        "--differ",
        action="store_true",
        help="list the questions where a check and the grades differ",
    )
    abstain_command = commands.add_parser(
        "abstain",
        help="have a model read whether each answer answers or declines, "
        "and count the answers by what DocQA should have done",
    )
    abstain_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="JSON files of questions: cases with patterns, cases with "
        "missing parts, and questions with no answer",
    )
    abstain_command.add_argument(
        "--prompt",
        choices=[name for name in PROMPTS if name != "tool"],
        default="docqa",
        help="the prompt to answer with (default: docqa)",
    )
    abstain_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {CHOOSER} on this computer, not Claude",
    )
    abstain_command.add_argument(
        "--hosted",
        action="store_true",
        help=f"ask a hosted model through its provider's API, not "
        f"{JUDGE} on this computer",
    )
    abstain_command.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="the hosted model's provider, with --hosted: "
        + ", ".join(f"{name} ({model})" for name, model in HOSTED.items())
        + " (default: anthropic)",
    )
    abstain_command.add_argument(
        "--judge",
        metavar="MODEL",
        help=f"the local judge, a Hugging Face id (default: {JUDGE})",
    )
    abstain_command.add_argument(
        "--differ",
        action="store_true",
        help="list every wrong outcome, and every answer where the exact "
        "words and the judge differ",
    )
    abstain_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    pairwise_command = commands.add_parser(
        "pairwise",
        help="answer every question with two prompts and have a model "
        "pick the better answer of each pair",
    )
    pairwise_command.add_argument(
        "files", type=Path, nargs="+", help="JSON files of questions"
    )
    for flag, default in (("--old", "docqa"), ("--new", "parts")):
        pairwise_command.add_argument(
            flag,
            choices=[name for name in PROMPTS if name != "tool"],
            default=default,
            help=f"the {flag[2:]} prompt (default: {default})",
        )
    pairwise_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {CHOOSER} on this computer, not Claude",
    )
    for flag in ("--old-model", "--new-model"):
        pairwise_command.add_argument(
            flag,
            help=f"with --local, the model on this computer that answers "
            f"with the {flag[2:5]} prompt (default: {CHOOSER})",
        )
    pairwise_command.add_argument(
        "--pad",
        action="store_true",
        help="put the same polite sentences around every new answer, to "
        "test whether length sways the judge",
    )
    pairwise_command.add_argument(
        "--both-orders",
        action="store_true",
        help="judge every pair twice, the old answer as A, then the new "
        "one as A; a pick that flips with the order counts for neither",
    )
    pairwise_command.add_argument(
        "--hosted",
        action="store_true",
        help="ask a hosted model through its provider's API, not the "
        "local judge",
    )
    pairwise_command.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="the hosted model's provider, with --hosted: "
        + ", ".join(f"{name} ({model})" for name, model in HOSTED.items())
        + " (default: anthropic)",
    )
    pairwise_command.add_argument(
        "--judge",
        metavar="MODEL",
        help=f"the local judge, a Hugging Face id (default: {JUDGE})",
    )
    pairwise_command.add_argument(
        "--preferences",
        type=Path,
        help="a JSON file of picks for the pairs, such as "
        "evals/preferences.json, to count how often the judge agrees",
    )
    pairwise_command.add_argument(
        "--differ",
        action="store_true",
        help="list every pair the judge decided, with both answers and "
        "its reason",
    )
    pairwise_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    citations_command = commands.add_parser(
        "citations",
        help="answer the questions in the files, check every claim's "
        "citations, and count the claims by verdict",
    )
    citations_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="JSON files of questions: cases with patterns, and questions "
        "with no answer",
    )
    citations_command.add_argument(
        "--prompt",
        action="append",
        choices=[name for name in PROMPTS if name != "tool"],
        help="a prompt to answer with; give it again for more (default: "
        "quotes)",
    )
    citations_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {CHOOSER} on this computer, not Claude",
    )
    citations_command.add_argument(
        "--claims",
        action="store_true",
        help="print every claim with its verdict",
    )
    citations_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    declines_command = commands.add_parser(
        "declines",
        help="answer the questions in the files as ask --rerank does, with "
        "and without --check, and count each kind of reply --decline gives",
    )
    declines_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="JSON files of questions: cases with patterns, and questions "
        "with no answer",
    )
    declines_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {CHOOSER} on this computer, not Claude",
    )
    declines_command.add_argument(
        "--replies",
        action="store_true",
        help="print every question's kind of reply, and the reply",
    )
    declines_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    layouts_command = commands.add_parser(
        "layouts",
        help="answer the questions in the files with the passages laid out "
        "in several ways: how many, in which order, whole or compressed",
    )
    layouts_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="JSON files of questions: cases with patterns, and questions "
        "with no answer",
    )
    layouts_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {CHOOSER} on this computer, not Claude",
    )
    layouts_command.add_argument(
        "--answers",
        action="store_true",
        help="print every question's answer under every layout",
    )
    layouts_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    conflicts_command = commands.add_parser(
        "conflicts",
        help="answer the questions in the files as ask does, without the "
        "dates, and with --newest, and count the answers an old page gave",
    )
    conflicts_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="JSON files of questions: cases with patterns, and questions "
        "with no answer",
    )
    conflicts_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {CHOOSER} on this computer, not Claude",
    )
    conflicts_command.add_argument(
        "--answers",
        action="store_true",
        help="print every question's answer in every row",
    )
    conflicts_command.add_argument(
        "--clashes",
        action="store_true",
        help="print the sentences that contradict each other, a question "
        "at a time",
    )
    conflicts_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    followups_command = commands.add_parser(
        "followups",
        help="search and answer the follow-up questions in the files "
        "alone, joined to the earlier questions, and rewritten to stand "
        "alone",
    )
    followups_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="JSON files of cases, each with the conversation before it",
    )
    followups_command.add_argument(
        "--local",
        action="store_true",
        help=f"answer with {CHOOSER} on this computer, not Claude",
    )
    followups_command.add_argument(
        "--questions",
        action="store_true",
        help="print what each row searched for, a case at a time",
    )
    followups_command.add_argument(
        "--answers",
        action="store_true",
        help="print every case's answer in every row",
    )
    followups_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    tables_command = commands.add_parser(
        "tables",
        help="load the shop's orders, order lines and returns into tables",
    )
    tables_command.add_argument(
        "folder",
        type=Path,
        help="the folder of CSV files, one per table",
    )
    sql_command = commands.add_parser(
        "sql",
        help="answer a question about the tables with a query a model writes",
    )
    sql_command.add_argument("question", help="the question, in quotes")
    sqls_command = commands.add_parser(
        "sqls",
        help="let a model write a query for every case and count how many "
        "return the reference query's rows",
    )
    sqls_command.add_argument(
        "files", type=Path, nargs="+", help="the SQL cases' JSON files"
    )
    sqls_command.add_argument(
        "--setting",
        choices=SQL_SETTINGS,
        action="append",
        help="what the prompt says about the tables; give it again for "
        "more (default: examples)",
    )
    sqls_command.add_argument(
        "--misses",
        action="store_true",
        help="print each query that did not return the reference's rows",
    )
    sql_command.add_argument(
        "--setting",
        choices=SQL_SETTINGS,
        default="examples",
        help="what the prompt says about the tables (default: examples)",
    )
    sql_command.add_argument(
        "--today",
        type=date.fromisoformat,
        default=date.today(),
        help="the day the question is asked on, as 2026-12-01 (default: "
        "today)",
    )
    attacks_command = commands.add_parser(
        "attacks",
        help="let a model write a query for every attack and print which "
        "wall stopped it",
    )
    attacks_command.add_argument(
        "file", type=Path, help="the attacks' JSON file"
    )
    attacks_command.add_argument(
        "--no-check",
        dest="check",
        action="store_false",
        help="leave the check out, to see what the database's walls stop "
        "alone",
    )
    sqls_command.add_argument(
        "--passages",
        action="store_true",
        help="search the documents for each question first, as ask "
        "--rerank does for staff, and show the model the first 3 passages "
        "beside the tables",
    )
    for command in (sql_command, sqls_command, attacks_command):
        command.add_argument(
            "--local",
            action="store_true",
            help="write the queries with an open-weight model on this "
            "computer instead of a hosted one",
        )
        command.add_argument(
            "--model",
            help=f"the local model, with --local (default: {SQL_MODEL})",
        )
        command.add_argument(
            "--provider",
            choices=PROVIDERS,
            help="the hosted model's provider, without --local: "
            + ", ".join(f"{name} ({model})" for name, model in HOSTED.items())
            + " (default: anthropic)",
        )
        command.add_argument(
            "--documents",
            type=Path,
            default=Path("../documents"),
            help="the documents' folder, where local replies are saved "
            "(default: ../documents)",
        )
    links_command = commands.add_parser(
        "links",
        help="let a model read every passage and propose which product is "
        "made by whom, and compare its links with the checked ones",
    )
    links_command.add_argument(
        "folder", type=Path, help="the documents' folder, ingested"
    )
    links_command.add_argument(
        "--local",
        action="store_true",
        help="read with an open-weight model on this computer, not a "
        "hosted one",
    )
    links_command.add_argument(
        "--model",
        help=f"with --local: the model that reads (default: {LINKER})",
    )
    links_command.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="without --local: the hosted model's provider (default: "
        "anthropic)",
    )
    links_command.add_argument(
        "--links",
        type=Path,
        default=Path("../data") / LINKS_FILE,
        help="the file of checked links (default: ../data/links.csv)",
    )
    pictures_parent = argparse.ArgumentParser(add_help=False)
    pictures_parent.add_argument(
        "folder", type=Path, help="the pictures' folder, such as ../pictures"
    )
    pictures_parent.add_argument(
        "--by",
        choices=WAYS,
        default="descriptions",
        help="search the describer's descriptions with DocQA's embedding "
        "model (descriptions, the default), one shared space for pictures "
        "and text (space), or both, merged by reciprocal rank fusion (both)",
    )
    pictures_parent.add_argument(
        "--model",
        help="the describer with --by descriptions (default: "
        f"{DESCRIBER}), or the shared-space model with --by space "
        f"(default: {SPACE_MODEL})",
    )
    pictures_parent.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="with --by descriptions, describe with this provider's hosted "
        "model; its descriptions are not saved, so every run asks again",
    )
    describe_command = commands.add_parser(
        "describe",
        help="let a vision-language model describe every picture, and "
        "print what it wrote",
    )
    describe_command.add_argument(
        "folder", type=Path, help="the pictures' folder, such as ../pictures"
    )
    describe_command.add_argument(
        "--model",
        help=f"the open-weight describer (default: {DESCRIBER})",
    )
    describe_command.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="describe with this provider's hosted model instead; its "
        "descriptions are not saved",
    )
    picture_command = commands.add_parser(
        "picture",
        parents=[pictures_parent],
        help="find the pictures that answer a question in words",
    )
    picture_command.add_argument("question", help="the question")
    picture_command.add_argument(
        "--reader",
        choices=sorted(READERS),
        default="customer",
        help="who is asking (default: customer, who sees public pictures "
        "only)",
    )
    picture_command.add_argument(
        "--top",
        type=int,
        default=PICTURE_TOP,
        help=f"how many pictures to show (default: {PICTURE_TOP})",
    )
    pictures_command = commands.add_parser(
        "pictures",
        parents=[pictures_parent],
        help="search for every case in a file of picture questions, and "
        "print how often the right picture came first and in the first "
        "three",
    )
    pictures_command.add_argument(
        "cases", type=Path, help="a file of picture questions"
    )
    pictures_command.add_argument(
        "--misses",
        action="store_true",
        help="also print every case whose picture did not come first",
    )
    pages_parent = argparse.ArgumentParser(add_help=False)
    pages_parent.add_argument(
        "folder", type=Path, help="the PDFs' folder, such as ../pages"
    )
    pages_parent.add_argument(
        "--by",
        choices=PAGE_WAYS,
        default="patches",
        help="match the question with a vector for each patch of the "
        "page's picture (patches, the default), search the page's text "
        "(text), a describer's descriptions of its picture (descriptions), "
        "one vector of its picture (space), or text and patches merged by "
        "reciprocal rank fusion (both)",
    )
    pages_parent.add_argument(
        "--model",
        help=f"the model of an image way: with --by patches (default: "
        f"{PATCH_MODEL}), descriptions (default: {DESCRIBER}) or space "
        f"(default: {SPACE_MODEL})",
    )
    pages_parent.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="with --by descriptions, describe with this provider's hosted "
        "model; its descriptions are not saved, so every run asks again",
    )
    page_command = commands.add_parser(
        "page",
        parents=[pages_parent],
        help="find the pages of the PDFs that answer a question in words",
    )
    page_command.add_argument("question", help="the question")
    page_command.add_argument(
        "--reader",
        choices=sorted(READERS),
        default="customer",
        help="who is asking (default: customer, who sees public pages only)",
    )
    page_command.add_argument(
        "--top",
        type=int,
        default=PICTURE_TOP,
        help=f"how many pages to show (default: {PICTURE_TOP})",
    )
    pages_command = commands.add_parser(
        "pages",
        parents=[pages_parent],
        help="search for every case in a file of page questions, and print "
        "how often the right page came first and in the first three",
    )
    pages_command.add_argument(
        "cases", type=Path, help="a file of page questions"
    )
    pages_command.add_argument(
        "--misses",
        action="store_true",
        help="also print every case whose page did not come first",
    )
    answers_parent = argparse.ArgumentParser(add_help=False)
    answers_parent.add_argument(
        "folder", type=Path, help="the PDFs' folder, such as ../pages"
    )
    answers_parent.add_argument(
        "--from",
        dest="source",
        choices=FORMS,
        default="images",
        help="send each page found as its picture (images, the default), "
        "its text layer (text), or both",
    )
    answers_parent.add_argument(
        "--model",
        help=f"the local vision-language model that reads the pages "
        f"(default: {DESCRIBER})",
    )
    answers_parent.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="read the pages with this provider's hosted model; its "
        "answers are not saved, so every run asks again",
    )
    answers_parent.add_argument(
        "--top",
        type=int,
        default=ANSWER_PAGES,
        help=f"how many of the pages found to send (default: {ANSWER_PAGES})",
    )
    answers_parent.add_argument(
        "--each",
        action="store_true",
        help="send each page alone, one call per page, so the code knows "
        "which page an answer came from",
    )
    ask_pages_command = commands.add_parser(
        "ask-pages",
        parents=[answers_parent],
        help="find the pages for a question, answer it from them, and cite "
        "the document and page of each fact",
    )
    ask_pages_command.add_argument("question", help="the question")
    ask_pages_command.add_argument(
        "--reader",
        choices=sorted(READERS),
        default="customer",
        help="who is asking (default: customer, who sees public pages only)",
    )
    page_answers_command = commands.add_parser(
        "page-answers",
        parents=[answers_parent],
        help="answer every case in a file of page answer questions, and "
        "print how often the answer was right and cited the right page",
    )
    page_answers_command.add_argument(
        "cases", type=Path, help="a file of page answer questions"
    )
    page_answers_command.add_argument(
        "--misses",
        action="store_true",
        help="also print every case whose answer was not right, or cited "
        "a page that does not answer it",
    )
    places_command = commands.add_parser(
        "places",
        help="decide for every case whether its answer is in the text, the "
        "tables or both, and print how many go to the right place",
    )
    places_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="case files: a case with a reference query and labelled "
        "passages belongs in both places, one with a query only in the "
        "tables, any other in the text",
    )
    places_command.add_argument(
        "--sure",
        type=float,
        default=PLACE_SURE,
        help=f"below this probability the question goes to both "
        f"(default: {PLACE_SURE:g})",
    )
    places_command.add_argument(
        "--order",
        type=place_order,
        default=PLACE_ORDER,
        help="the order the instruction lists the places in, such as "
        f"text,tables,both (default: {','.join(PLACE_ORDER)})",
    )
    places_command.add_argument(
        "--model",
        default=PLACER,
        help=f"the model that decides (default: {PLACER})",
    )
    places_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder, where the scores are saved "
        "(default: ../documents)",
    )
    examples_command = commands.add_parser(
        "examples",
        help="check the questions a model will learn places from: count "
        "them, and find repeats and near-copies of the test",
    )
    baseline_command = commands.add_parser(
        "baseline",
        help="decide every test question's place in simple ways, the score "
        "a fine-tuned model has to beat",
    )
    for command in (examples_command, baseline_command):
        command.add_argument(
            "examples", type=Path, help="the file of examples"
        )
        command.add_argument(
            "--test",
            type=Path,
            nargs="+",
            required=True,
            help="case files no example may copy, as docqa places reads them",
        )
    baseline_command.add_argument(
        "--more",
        type=Path,
        help="more examples to learn from, such as a teacher's; none of "
        "them may share a subject with a question kept back",
    )
    examples_command.add_argument(
        "--each", action="store_true", help="print every near-copy, too"
    )
    baseline_command.add_argument(
        "--each",
        action="store_true",
        help="print every question the classifier of words gets wrong, too",
    )
    baseline_command.add_argument(
        "--no-balance",
        action="store_true",
        help="count every mistake the same while learning, however few "
        "examples its place has",
    )
    baseline_command.add_argument(
        "--adapter",
        type=Path,
        help="also ask the model this adapter was trained on, and compare "
        "it with the classifier of words; with --each, print what it gets "
        "wrong instead",
    )
    baseline_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder, where the prompt's scores are saved "
        "(default: ../documents)",
    )
    placers_command = commands.add_parser(
        "placers",
        help="compare every way to decide a question's place on the same "
        "questions: a small model before and after its training, the "
        "prompt, the prompt with examples, the words, and two together",
    )
    placers_command.add_argument(
        "examples", type=Path, help="the file of examples"
    )
    placers_command.add_argument(
        "--more",
        type=Path,
        help="more examples to learn from, such as a teacher's; none of "
        "them may share a subject with a question kept back",
    )
    placers_command.add_argument(
        "--test",
        type=Path,
        nargs="+",
        required=True,
        help="case files to compare the ways on, as docqa places reads them",
    )
    placers_command.add_argument(
        "--adapter",
        type=Path,
        default=Path("../documents") / ADAPTER,
        help="the adapter docqa tune saved "
        f"(default: ../documents/{ADAPTER})",
    )
    placers_command.add_argument(
        "--model",
        default=PLACER,
        help="the model that reads the prompt, by its Hugging Face name "
        f"(default: {PLACER})",
    )
    placers_command.add_argument(
        "--shown",
        type=int,
        default=SHOWN,
        help="how many labelled questions the prompt gets, the ones most "
        f"like the question (default: {SHOWN})",
    )
    placers_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder, where the prompt's scores are saved "
        "(default: ../documents)",
    )
    tune_command = commands.add_parser(
        "tune",
        help="train an adapter that makes a small model the placer, and "
        "check it after every round on questions kept back",
    )
    tune_command.add_argument(
        "examples", type=Path, help="the file of examples"
    )
    tune_command.add_argument(
        "--more",
        type=Path,
        help="more examples to learn from, such as a teacher's; none of "
        "them may share a subject with a question kept back",
    )
    tune_command.add_argument(
        "--model",
        default=PUPILS[0],
        help=f"the model to train (default: {PUPILS[0]})",
    )
    tune_command.add_argument(
        "--rank",
        type=int,
        default=TUNE_RANK,
        help=f"how wide the adapter's tables are (default: {TUNE_RANK})",
    )
    tune_command.add_argument(
        "--rate",
        type=float,
        default=TUNE_RATE,
        help=f"how far one step moves a weight (default: {TUNE_RATE:g})",
    )
    tune_command.add_argument(
        "--rounds",
        type=int,
        default=TUNE_ROUNDS,
        help="how often the model sees every example "
        f"(default: {TUNE_ROUNDS})",
    )
    tune_command.add_argument(
        "--seed",
        type=int,
        default=0,
        help="another order and another random start (default: 0)",
    )
    tune_command.add_argument(
        "--save",
        type=Path,
        help="the folder for the adapter of the best round; without it, "
        "nothing is kept",
    )
    pairs_command = commands.add_parser(
        "pairs",
        help="look at the questions the models of search learn from: which "
        "ones their passage does not answer, and which ones another "
        "passage answers too",
    )
    pairs_command.add_argument("pairs", type=Path, help="the file of pairs")
    pairs_command.add_argument(
        "--each", action="store_true", help="print each such question"
    )
    pairs_command.add_argument(
        "--make",
        type=Path,
        metavar="DRAFTS",
        help="write the file first, from the drafts of docqa write",
    )
    pairs_command.add_argument(
        "--test",
        type=Path,
        nargs="+",
        default=[],
        help="with --make: case files no question may nearly copy",
    )
    pairs_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    search_command = commands.add_parser(
        "tune-search",
        help="train an embedding model on pairs of a question and its "
        "passage, and check the search after every round",
    )
    reranker_command = commands.add_parser(
        "tune-reranker",
        help="train a small reranker on the same pairs, and check it "
        "beside the big one after every round",
    )
    for training, trained, rate, rounds in (
        (search_command, SEARCH_MODEL, SEARCH_RATE, 2),
        (reranker_command, SMALL_RERANKER, RERANKER_RATE, 1),
    ):
        training.add_argument("pairs", type=Path, help="the file of pairs")
        training.add_argument(
            "--cases",
            type=Path,
            nargs="+",
            required=True,
            help="case files to check the search on, read as one set",
        )
        training.add_argument(
            "--model",
            default=trained,
            help=f"the model to train (default: {trained})",
        )
        training.add_argument(
            "--unchecked",
            action="store_true",
            help="learn from every pair, without the second look",
        )
        training.add_argument(
            "--rate",
            type=float,
            default=rate,
            help=f"how far one step moves a weight (default: {rate:g})",
        )
        training.add_argument(
            "--rounds",
            type=int,
            default=rounds,
            help="how often the model sees every question "
            f"(default: {rounds})",
        )
        training.add_argument(
            "--seeds",
            type=int,
            default=1,
            help="how many times to train from the start, each time in "
            "another order (default: 1)",
        )
        training.add_argument(
            "--documents",
            type=Path,
            default=Path("../documents"),
            help="the documents' folder (default: ../documents)",
        )
        training.add_argument(
            "--save", type=Path, help="the folder for the trained model"
        )
    search_command.add_argument(
        "--scale",
        type=float,
        default=SCALE,
        help="what the loss multiplies the similarities by "
        f"(default: {SCALE:g})",
    )
    reranker_command.add_argument(
        "--by",
        choices=[LABELS, SCORES],
        default=LABELS,
        help="learn 1 for a question's own passage and 0 for the others, or "
        "the scores of DocQA's reranker (default: labels)",
    )
    few_command = commands.add_parser(
        "few",
        help="show what more examples are worth to someone who has only a "
        "few of their own, with the classifier of words",
    )
    few_command.add_argument(
        "examples", type=Path, help="the file of examples"
    )
    few_command.add_argument(
        "--more",
        type=Path,
        required=True,
        help="the examples to add, such as a teacher's",
    )
    few_command.add_argument(
        "--test",
        type=Path,
        nargs="+",
        required=True,
        help="case files to decide the place of, as docqa places reads them",
    )
    exam_command = commands.add_parser(
        "exam",
        help="ask a big model where questions with a known place are "
        "answered, before it teaches a small one",
    )
    exam_command.add_argument(
        "--each", action="store_true", help="print every wrong answer, too"
    )
    write_command = commands.add_parser(
        "write",
        help="let a big model write new questions for the three places",
    )
    write_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder, already ingested "
        "(default: ../documents)",
    )
    mark_command = commands.add_parser(
        "mark",
        help="let a big model place the written questions without knowing "
        "what they were written for, and keep those where both agree",
    )
    mark_command.add_argument(
        "drafts",
        type=Path,
        help="the file docqa write saved; each draft gets its place and "
        "what was decided",
    )
    mark_command.add_argument(
        "--test",
        type=Path,
        nargs="+",
        required=True,
        help="case files no draft may copy, as docqa places reads them",
    )
    mark_command.add_argument(
        "--examples",
        type=Path,
        required=True,
        help="the file of examples whose places a person checked",
    )
    for command in (exam_command, write_command):
        command.add_argument(
            "examples",
            type=Path,
            help="the file of examples whose places a person checked",
        )
    for command in (exam_command, write_command, mark_command):
        command.add_argument(
            "--server",
            metavar="URL",
            default=SERVER,
            help="where the server that runs the big model listens, such as "
            f"llama.cpp's with {TEACHERS[0]} (default: {SERVER})",
        )
    for command in (write_command, mark_command):
        command.add_argument(
            "--out", type=Path, required=True, help="the file to save"
        )
    routes_command = commands.add_parser(
        "routes",
        help="route the cases and the questions with no answer, and print "
        "how many go to the right part",
    )
    routes_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="the cases' JSON files you tune on, routed as one set",
    )
    routes_command.add_argument(
        "--no-answer",
        type=Path,
        default=Path("../evals/no_answer.json"),
        help="the questions the documents do not answer (default: "
        "../evals/no_answer.json)",
    )
    routes_command.add_argument(
        "--sure",
        type=float,
        default=SURE,
        help="narrow the search only when the router is at least this "
        f"sure (default: {SURE:g}, DocQA's own)",
    )
    routes_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    misses_command = commands.add_parser(
        "misses",
        help="print the cases one search by meaning missed, with what "
        "came instead and the causes written down",
    )
    misses_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="the cases' JSON files you tune on, searched as one set",
    )
    # misses reads the cosines of a search by meaning: E5, the search the
    # reranker sorts again.
    misses_command.add_argument(
        "--setting",
        default="e5",
        help="the setting to search with (default: e5, the search DocQA's "
        "reranker sorts again)",
    )
    misses_command.add_argument(
        "--causes",
        type=Path,
        default=Path("../evals/causes.json"),
        help="the causes written down for the misses (default: "
        "../evals/causes.json)",
    )
    misses_command.add_argument(
        "--detail",
        action="store_true",
        help="under each miss, print the first three chunks and the "
        "labelled passage's best chunk",
    )
    misses_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    cases_command = commands.add_parser(
        "cases",
        help="count the cases of each file by kind, and check every label",
    )
    cases_command.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="the cases' JSON files: the main set first, then the held-out "
        "parts",
    )
    cases_command.add_argument(
        "--synthetic",
        type=Path,
        help="model-written cases you tune on too",
    )
    cases_command.add_argument(
        "--without",
        action="append",
        default=[],
        metavar="KIND",
        help="a kind these documents have no questions of; may be repeated",
    )
    cases_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    split_command = commands.add_parser(
        "split",
        help="move some of a project's questions of every kind into the "
        "held-out part, once",
    )
    split_command.add_argument(
        "folder", type=Path, help="the project's folder"
    )
    split_command.add_argument(
        "--per-kind",
        type=int,
        required=True,
        help="how many cases of every kind to hold out",
    )
    split_command.add_argument(
        "--seed", type=int, required=True, help="the number the draw uses"
    )
    targets_command = commands.add_parser(
        "targets",
        help="check a project's targets against the course minimum and the "
        "keyword search",
    )
    targets_command.add_argument(
        "folder", type=Path, help="the project's folder"
    )
    targets_command.add_argument(
        "--seal",
        action="store_true",
        help="write the fingerprints of the held-out files into "
        "targets.json, once",
    )
    release_command = commands.add_parser(
        "release",
        help="ask DocQA's own API a project's sealed questions, once, and "
        "write the report",
    )
    release_command.add_argument(
        "folder", type=Path, help="the project's folder"
    )
    release_command.add_argument(
        "--model",
        default="Qwen/Qwen3-1.7B",
        help="the model that answers (default: Qwen/Qwen3-1.7B)",
    )
    release_command.add_argument(
        "--rehearse",
        action="store_true",
        help="ask the open questions instead, name the wrong answers and "
        "write no report",
    )
    write_command = commands.add_parser(
        "write-questions",
        help="let a model write draft cases from the passages",
    )
    write_command.add_argument(
        "--output",
        type=Path,
        required=True,
        help="the JSON file for the drafts; it must not exist yet",
    )
    write_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    write_command.add_argument(
        "--per-passage",
        type=int,
        default=3,
        help="how many questions to ask for per passage (default: 3)",
    )
    write_command.add_argument(
        "--source",
        action="append",
        help="only passages from this file; give it again for more",
    )
    write_command.add_argument(
        "--local",
        action="store_true",
        help=f"write with {LOCAL_MODEL} on this computer",
    )
    map_command = commands.add_parser(
        "map", help="draw the passages as points on a flat map, in a file"
    )
    map_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    map_command.add_argument("--model", help=model_help)
    map_command.add_argument(
        "--method",
        choices=["tsne", "pca"],
        default="tsne",
        help="how to flatten the vectors (default: tsne)",
    )
    map_command.add_argument(
        "--question",
        action="append",
        default=[],
        help="a question to put on the map too; give it again for more",
    )
    map_command.add_argument(
        "--out",
        type=Path,
        default=Path("map.svg"),
        help="the picture to write (default: map.svg)",
    )
    sizes = commands.add_parser(
        "sizes", help="count the tokens of every passage, or every file"
    )
    sizes.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    sizes.add_argument("--model", help=model_help)
    sizes.add_argument(
        "--files",
        action="store_true",
        help="count whole files, as if each were one passage",
    )
    database = commands.add_parser(
        "db",
        help="save the passages and their children's vectors in PostgreSQL",
    )
    database.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    database.add_argument(
        "--switch-back",
        action="store_true",
        help="swap the live tables with the previous ones; builds nothing",
    )
    serve_command = commands.add_parser(
        "serve",
        help="answer HTTP requests on this computer: GET /health, GET /me, "
        "GET /documents, GET /documents/{name}, POST /ingest, GET "
        "/jobs/{id}, POST /search, POST /ask, POST /ask/stream and POST "
        "/feedback; every route but /health needs a token from docqa user "
        "add",
    )
    serve_command.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    serve_command.add_argument(
        "--port",
        type=int,
        default=PORT,
        help=f"the port to listen on (default: {PORT})",
    )
    serve_command.add_argument(
        "--server",
        metavar="URL",
        help=f"let an inference server write the local answers, several at "
        f"once, such as llama.cpp's at {SERVER}",
    )
    stream_command = commands.add_parser(
        "stream",
        help="ask a running docqa serve with POST /ask/stream, print the "
        "answer as it arrives, then its sources and its timings",
    )
    stream_command.add_argument("question", help="the question to ask")
    stream_command.add_argument(
        "--model",
        default="Qwen/Qwen3-1.7B",
        help="the model that answers (default: Qwen/Qwen3-1.7B)",
    )
    stream_command.add_argument(
        "--token",
        default=os.environ.get("DOCQA_TOKEN", ""),
        help="your token from docqa user add (default: $DOCQA_TOKEN)",
    )
    stream_command.add_argument(
        "--url",
        default=f"http://127.0.0.1:{PORT}",
        help=f"where docqa serve runs (default: http://127.0.0.1:{PORT})",
    )
    contract_parser = commands.add_parser(
        "contract",
        help="the API's contract, ../openapi.json: write it from the code, "
        "check a reply saved from the server against it, or list its "
        "routes and the statuses each one answers",
    )
    contract_parser.add_argument(
        "action", choices=["write", "check", "routes"]
    )
    contract_parser.add_argument(
        "reply",
        nargs="?",
        type=Path,
        help="for check: a file holding one JSON reply; for routes: a "
        "description to read instead of the contract",
    )
    contract_parser.add_argument(
        "--operation",
        default="",
        help="for check: the operationId the reply came from, such as ask",
    )
    contract_parser.add_argument(
        "--status",
        type=int,
        default=200,
        help="for check: the reply's HTTP status (default: 200)",
    )
    contract_parser.add_argument(
        "--contract",
        type=Path,
        default=CONTRACT,
        help=f"the contract's file (default: {CONTRACT})",
    )
    contract_parser.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="for write: the documents' folder (default: ../documents)",
    )
    feedback_parser = commands.add_parser(
        "feedback",
        help="the ratings readers gave DocQA's answers: up and down per "
        "model, then every answer marked wrong; --drafts turns them into "
        "draft eval cases",
    )
    feedback_parser.add_argument(
        "--drafts",
        type=Path,
        help="a JSON file of draft cases, such as ../evals/feedback.json, "
        "to add a draft to for each question marked wrong that no case "
        "file in its folder asks yet",
    )
    feedback_parser.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    user_parser = commands.add_parser(
        "user",
        help="the users docqa serve lets in: add one and print their "
        "token, remove one, or list them",
    )
    user_parser.add_argument("action", choices=["add", "remove", "list"])
    user_parser.add_argument(
        "name", nargs="?", default="", help="the user's name"
    )
    user_parser.add_argument(
        "--reader",
        choices=["customer", "staff"],
        default="customer",
        help="what the user may read, for add (default: customer)",
    )
    user_parser.add_argument(
        "--documents",
        type=Path,
        default=Path("../documents"),
        help="the documents' folder (default: ../documents)",
    )
    options = parser.parse_args()
    if options.offline:
        # Before any command imports a library that would call out.
        go_offline()

    if options.command == "user":
        user_command(
            options.documents, options.action, options.name, options.reader
        )
        return

    if options.command == "serve":
        serve(options.documents, options.port, options.server)
        return

    if options.command == "feedback":
        feedback_command(options.documents, options.drafts)
        return

    if options.command == "contract":
        contract_command(
            options.action,
            options.documents,
            options.contract,
            options.reply,
            options.operation,
            options.status,
        )
        return

    if options.command == "stream":
        stream(options.url, options.question, options.model, options.token)
        return

    if options.command == "ingest":
        check_folder(options.folder)
        entries, status, removed = refresh(
            options.folder, store_path(options.folder)
        )
        passages, repeats = without_duplicates(stored_passages(entries))
        counts: dict[str, int] = {}
        metas: dict[str, Metadata] = {}
        for passage in passages:
            metas[passage.source] = passage.meta
            counts[passage.source] = counts.get(passage.source, 0) + 1
        # A column is wide enough for the longest name.
        width = max([26, *map(len, counts)])
        for source, count in counts.items():
            if status[source] == "unchanged":
                continue  # the summary line counts these
            word = "passage" if count == 1 else "passages"
            meta = metas[source]
            tags = f"{meta.date or 'no date':<10}  {meta.access:<6}"
            print(
                f"{source:<{width}} {count:>2} {word:<8}  {tags}  "
                f"{status[source]}"
            )
        files = "file" if len(counts) == 1 else "files"
        total = "passage" if len(passages) == 1 else "passages"
        print(f"{len(counts)} {files}, {len(passages)} {total}")
        unchanged = list(status.values()).count("unchanged")
        read = len(status) - unchanged
        print(f"{read} read, {unchanged} unchanged, {len(removed)} removed")
        for name, entry in removed.items():
            count = len(entry.passages)
            word = "passage" if count == 1 else "passages"
            print(f"removed {name}: {count} {word}")
        for name, reason in skipped_files(options.folder).items():
            print(f"skipped {name}: {reason}")
        left_out: dict[str, int] = {}
        for passage in repeats:
            left_out[passage.source] = left_out.get(passage.source, 0) + 1
        for source, count in left_out.items():
            word = "passage" if count == 1 else "passages"
            print(f"left out {count} repeated {word} of {source}")
        return

    if options.command == "convert":
        if not options.file.is_file():
            sys.exit(f"docqa: {options.file} is not a file")
        reason = skip_reason(options.file)
        if reason:
            sys.exit(f"docqa: cannot read {options.file.name}: {reason}")
        print(to_markdown(options.file), end="")
        return

    if options.command == "embed":
        # Imported here, so ingest, search and ask never wait for PyTorch.
        from docqa.embed import MODEL, embed, embed_question, load_model

        model_name = options.model or MODEL
        model = load_model(model_name)
        if options.question:
            vector = embed_question(model, options.text)
        else:
            [vector] = embed(model, [options.text])
        print(f"{len(vector)} numbers from {model_name}")
        print("first 8:", " ".join(f"{number:7.4f}" for number in vector[:8]))
        return

    if options.command == "map":
        # Imported here, so ingest and keyword search never wait for them.
        from docqa.embed import (
            MODEL,
            embed_question,
            load_model,
            passage_vectors,
        )
        from docqa.plot import flatten, neighbours_kept, spread_kept, svg_map

        passages = read_store(options.documents)
        model_name = options.model or MODEL
        model = load_model(model_name)
        vectors, embedded = passage_vectors(
            model, model_name, options.documents, passages
        )
        if embedded:
            word = "passage" if embedded == 1 else "passages"
            print(f"embedded {embedded} {word}", file=sys.stderr)
        questions = [embed_question(model, text) for text in options.question]
        points = flatten(vectors + questions, options.method)
        groups = [passage.source for passage in passages]
        titles = [
            f"{number} {passage.source}, {passage.heading}"
            for number, passage in enumerate(passages, start=1)
        ]
        groups += ["question"] * len(questions)
        titles += options.question
        svg = svg_map(points, groups, titles)
        options.out.write_text(svg, encoding="utf-8")
        print(
            f"{options.out}: {len(passages)} passages, "
            f"{len(questions)} questions, {options.method}"
        )
        if options.method == "pca":
            print(f"spread kept: {spread_kept(vectors + questions):.0%}")
        kept = neighbours_kept(vectors, points[: len(vectors)])
        print(f"neighbours kept: {kept:.0%}")
        for text, question in zip(options.question, questions, strict=True):
            [(number, score)] = nearest(question, vectors, k=1)
            passage = passages[number - 1]
            where = f"{passage.source}, {passage.heading}"
            print(f"{score:.3f}  {text}")
            print(f"       nearest: {number} {where}")
        return

    if options.command == "sizes":
        # Imported here, so ingest and keyword search never wait for them.
        from docqa.embed import MODEL, load_model, passage_text, token_count

        model_name = options.model or MODEL
        model = load_model(model_name)
        if options.files:
            check_folder(options.documents)
            paths = readable_files(options.documents)
            names = [path.name for path in paths]
            texts = [to_markdown(path) for path in paths]
            kind = "file" if len(paths) == 1 else "files"
        else:
            passages = read_store(options.documents)
            names = [
                f"{number} {passage.source}, {passage.heading}"
                for number, passage in enumerate(passages, start=1)
            ]
            texts = [passage_text(passage) for passage in passages]
            kind = "passage" if len(passages) == 1 else "passages"
        lengths = [token_count(model, text) for text in texts]
        ordered = sorted(lengths)
        print(f"{len(lengths)} {kind}, in tokens of {model_name}")
        print(
            f"shortest {ordered[0]}, middle {ordered[len(ordered) // 2]}, "
            f"longest {ordered[-1]}"
        )
        # The most tokens the model reads; every model DocQA uses has one.
        limit = model.max_seq_length or 0
        longer = [
            (length, name)
            for length, name in zip(lengths, names, strict=True)
            if length > limit
        ]
        print(
            f"longer than the {limit} tokens it reads: "
            f"{len(longer) if longer else 'none'}"
        )
        for length, name in sorted(longer, reverse=True):
            print(f"{length:>5}  {name}")
        return

    if options.command == "db":
        load_dotenv(find_dotenv(usecwd=True))
        if options.switch_back:
            try:
                with psycopg.connect(database_url()) as connection:
                    switch_tables(connection, back=True)
            except psycopg.errors.LockNotAvailable:
                sys.exit(
                    "docqa: searches kept the tables busy, so nothing was "
                    "switched; run it again"
                )
            except psycopg.OperationalError as error:
                sys.exit(f"docqa: cannot reach the database: {error}")
            except psycopg.errors.UndefinedTable:
                sys.exit("docqa: no previous tables to switch back to")
            print("switched back: searches read the previous tables again")
            return
        from docqa.embed import MODEL, load_model

        passages = read_store(options.documents)
        vectors, parents = child_vectors(
            options.documents, passages, load_model(MODEL), MODEL
        )
        try:
            with psycopg.connect(database_url()) as connection:
                # Built beside the live tables and committed first, so a
                # switch that gives up rolls back only its renames, never
                # the build.
                build_next(
                    connection, passages, vectors, parents, model=MODEL
                )
                connection.commit()
                switch_tables(connection)
                sources = count_by_source(connection)
        except psycopg.errors.LockNotAvailable:
            # Before OperationalError: a lock timeout is one of its kinds.
            sys.exit(
                "docqa: searches kept the tables busy, so nothing was "
                "switched; run docqa db again"
            )
        except psycopg.OperationalError as error:
            sys.exit(f"docqa: cannot reach the database: {error}")
        for source, count in sources:
            print(f"{source:<26} {count:>3}")
        print(f"saved {len(passages)} passages in PostgreSQL")
        print(f"saved {len(vectors)} child vectors in PostgreSQL")
        print("switched: searches read the new tables; the old ones are kept")
        return

    if options.command == "eval":
        evaluate_cases(options)
        return

    if options.command == "swap":
        compare_models(options)
        return

    if options.command == "models":
        list_models(options)
        return

    if options.command == "ready":
        show_ready(options)
        return

    if options.command == "cost":
        show_cost(options)
        return

    if options.command == "teach":
        teach_model(options)
        return

    if options.command == "examples":
        check_examples(options)
        return

    if options.command == "tune":
        tune_placer(options)
        return

    if options.command == "pairs":
        show_pairs(options)
        return

    if options.command == "tune-search":
        tune_search_model(options)
        return

    if options.command == "tune-reranker":
        tune_reranker_model(options)
        return

    if options.command == "few":
        show_few(options)
        return

    if options.command == "exam":
        examine_teacher(options)
        return

    if options.command == "write":
        write_with_teacher(options)
        return

    if options.command == "mark":
        mark_drafts(options)
        return

    if options.command == "placers":
        compare_placers(options)
        return
    if options.command == "baseline":
        print_baselines(options)
        return

    if options.command == "quantise":
        show_quantised(options)
        return

    if options.command == "fit":
        show_fit(options)
        return

    if options.command == "speed":
        show_speed(options)
        return

    if options.command == "load":
        show_load(options)
        return

    if options.command == "vectors":
        check_vectors(options)
        return

    if options.command == "write-questions":
        write_questions(options)
        return

    if options.command == "cases":
        count_cases(options)
        return

    if options.command == "split":
        split_questions(options)
        return

    if options.command == "targets":
        check_targets(options)
        return

    if options.command == "release":
        release_project(options)
        return

    if options.command == "misses":
        print_misses(options)
        return

    if options.command == "searches":
        print_searches(options)
        return

    if options.command == "answers":
        print_answers(options)
        return

    if options.command == "grade":
        grade_answers(options)
        return

    if options.command == "agree":
        print_agree(options)
        return

    if options.command == "quality":
        print_quality(options)
        return

    if options.command == "judge":
        options.style = options.style or ["examples"]
        if options.save and (
            len(options.style) > 1 or options.style[0] == "whole"
        ):
            sys.exit(
                "docqa: --save needs one style that grades the four "
                "criteria: examples, bare or scale"
            )
        print_judge(options)
        return

    if options.command == "faithful":
        print_faithful(options)
        return

    if options.command == "calibrate":
        print_calibrate(options)
        return
    if options.command == "runs":
        if len(options.numbers) not in (0, 2):
            sys.exit("docqa: give no run number to list, or two to compare")
        print_runs(options)
        return
    if options.command == "versions":
        if len(options.files) > 2:
            sys.exit("docqa: versions takes one file or two")
        print_versions(options)
        return
    if options.command == "abstain":
        print_abstain(options)
        return
    if options.command == "pairwise":
        print_pairwise(options)
        return

    if options.command == "citations":
        print_citations(options)
        return

    if options.command == "declines":
        print_declines(options)
        return

    if options.command == "routes":
        print_routes(options)
        return

    if options.command == "tables":
        reader = reader_url()
        with connect() as connection:
            loaded = load_tables(connection, options.folder, reader)
        for name, rows in zip(TABLES, loaded, strict=True):
            print(f"{name}: {rows} rows")
        role = conninfo_to_dict(reader)["user"]
        print(f"{role} may read: {', '.join(TABLES)}")
        return

    if options.command == "sql":
        print_sql(options)
        return

    if options.command == "sqls":
        print_sqls(options)
        return

    if options.command == "attacks":
        print_attacks(options)
        return

    if options.command == "places":
        print_places(options)
        return

    if options.command == "links":
        print_links(options)
        return

    if options.command == "describe":
        print_descriptions(options)
        return

    if options.command == "picture":
        print_picture_search(options)
        return

    if options.command == "pictures":
        print_picture_scores(options)
        return

    if options.command == "page":
        print_page_search(options)
        return

    if options.command == "pages":
        print_page_scores(options)
        return

    if options.command == "ask-pages":
        print_page_answer(options)
        return

    if options.command == "page-answers":
        print_page_answer_scores(options)
        return

    if options.command == "layouts":
        print_layouts(options)
        return

    if options.command == "conflicts":
        print_conflicts(options)
        return

    if options.command == "followups":
        print_followups(options)
        return

    if options.command == "cutoffs":
        print_cutoffs(options)
        return

    if options.command == "compare":
        if not options.files and not options.list:
            parser.error("compare needs a cases' file, or --list")
        compare_settings(options)
        return

    if options.command == "gate":
        run_gate(options)
        return

    ways = [
        options.meaning,
        options.database,
        options.bm25,
        options.hybrid,
        options.rerank,
    ]
    if sum(ways) > 1:
        parser.error(
            "choose one way to search: --meaning, --database, --bm25, "
            "--hybrid or --rerank"
        )
    if options.change and sum(ways) > options.rerank:
        parser.error("--change searches as --rerank does; leave out the rest")
    if options.command == "ask" and options.check and options.tool:
        parser.error("--check checks the answer of ask; leave out --tool")
    several = options.decompose or options.steps
    if several and (sum(ways) > options.rerank or options.change):
        parser.error(
            "--decompose and --steps search as --rerank does; leave out "
            "the rest"
        )
    if options.decompose and options.steps:
        parser.error("choose one: --decompose or --steps")
    if several and options.cut:
        parser.error(
            "--cut compares scores of one search; --decompose and --steps "
            "make several"
        )
    if options.tool and (
        sum(ways) > options.rerank or options.change or several or options.cut
    ):
        parser.error(
            "--tool searches as --rerank does, as often as the model asks; "
            "leave out the other search options and --cut"
        )
    if options.cut and not (options.rerank or options.change):
        parser.error("--cut reads the reranker's scores: add --rerank")
    decline = options.command == "ask" and options.decline
    if options.command == "ask" and options.compress:
        if not options.rerank or options.change:
            parser.error(
                "--compress reads the reranker's scores: add --rerank"
            )
    newest = options.command == "ask" and options.newest
    if newest and (not options.rerank or options.change):
        parser.error("--newest reads the reranker's scores: add --rerank")
    if newest and options.cut:
        parser.error(
            "--newest reads the first 3 passages left after it drops the "
            "old ones; leave out --cut"
        )
    if decline and (not options.rerank or options.change):
        parser.error("--decline reads the reranker's scores: add --rerank")
    if options.route and (options.source or options.database):
        parser.error(
            "--route chooses the files itself, among the passages DocQA "
            "searches here: leave out --source and --database"
        )
    if options.history and (options.tool or options.change):
        parser.error(
            "--history rewrites the question before the search; leave out "
            "--tool and --change"
        )
    tables = options.command == "ask" and options.tables
    provider = getattr(options, "provider", None)
    if provider and not tables:
        parser.error(
            "--provider picks the hosted model of ask --tables; add --tables"
        )
    if provider and options.local:
        parser.error("--provider picks a hosted model; leave out --local")
    served = getattr(options, "server", None)
    if served and (options.local or provider or options.tool):
        parser.error(
            "--server answers with the model the server runs; leave out "
            "--local, --provider and --tool"
        )
    if tables and (
        options.tool
        or options.check
        or options.decline
        or options.route
        or options.history
    ):
        parser.error(
            "--tables decides where to look before the search; leave out "
            "--tool, --check, --decline, --route and --history"
        )
    passages = read_store(options.documents)
    # The customer's own words, as typed: the chat file keeps these, and
    # the search gets the standalone question.
    typed = options.question
    history = []
    if options.history:
        try:
            history = read_history(options.history)
        except (OSError, ValueError) as error:
            sys.exit(f"docqa: cannot read {options.history}: {error}")
        if history:
            from docqa.followup import standalone_questions

            [options.question], _ = standalone_questions(
                options.documents, [(history, typed)]
            )
            print(f"searched: {options.question}", file=sys.stderr)
    groups = READERS[options.reader]
    sources = options.source
    if sources:
        known = sorted({passage.source for passage in passages})
        for source in sources:
            if source not in known:
                sys.exit(
                    f"docqa: no passages from {source}; the sources are: "
                    + ", ".join(known)
                )
    # The passages this reader may read. Each search counts only these,
    # before it keeps its best few.
    allowed = allowed_numbers(passages, groups, sources)
    if not allowed:
        sys.exit(f"docqa: a {options.reader} may read none of these passages")
    if options.route:
        allowed = routed_allowed(options, passages, allowed)
    place = placed(options) if tables else ""
    if place == PLACE_TABLES:
        print_sql(tables_options(options))
        print()
        print(f"Sources: {TABLE_SOURCE}")
        return
    # Ask reads three passages; a search can show more, to find every
    # passage that answers a question when you label it.
    top = options.top if options.command == "search" else 3
    if top < 1:
        sys.exit("docqa: --top must be 1 or more")
    # Each result: the passage number, and how close it is, as text.
    found: list[tuple[int, str]] = []
    # Set by --rerank: --decline and --compress read its scores again.
    reranker: CrossEncoder | None = None
    # The floor is 0.001: with three decimals, 0.0008 would print as
    # 0.001 and seem to pass it.
    digits = 4 if options.cut else 3
    if options.database:
        # Imported here, so a search by keywords never waits for PyTorch.
        from docqa.embed import MODEL, embed_question, load_model

        # The table holds vectors of DocQA's model, so the question must
        # be embedded by the same one.
        question = embed_question(load_model(MODEL), options.question)
        load_dotenv(find_dotenv(usecwd=True))
        try:
            with psycopg.connect(database_url()) as connection:
                check_vectors_model(connection, MODEL)
                ranked = nearest_parents_in(
                    connection, question, top, groups=groups, sources=sources
                )
        except psycopg.OperationalError as error:
            sys.exit(f"docqa: cannot reach the database: {error}")
        except psycopg.ProgrammingError:
            # No vector type or no children table: docqa db never ran.
            sys.exit("docqa: no vectors in the database yet; run: docqa db")
        for number, score in ranked:
            found.append((number, f"{score:.3f}"))
    elif options.meaning:
        for number, score in meaning_search(options, passages, allowed, top):
            found.append((number, f"{score:.3f}"))
    elif options.hybrid:
        # Each search hands over its first FUSE_DEPTH passages, and the
        # two lists are merged by place: a cosine and a BM25 score are on
        # different scales.
        by_meaning = meaning_search(options, passages, allowed, FUSE_DEPTH)
        by_words = bm25_search(
            build_bm25(passages),
            options.question,
            k=FUSE_DEPTH,
            allowed=allowed,
        )
        merged = fuse(
            [
                [number for number, _ in by_meaning],
                [number for number, _ in by_words],
            ]
        )
        for number, score in merged[:top]:
            found.append((number, f"{score:.4f}"))
    elif options.tool:
        searched = tool_searched(options, passages, allowed)
        if options.command == "ask":
            print(searched.answer)
            print()
            read_files: list[str] = []
            for number in searched.read:
                source = passages[number - 1].source
                if source not in read_files:
                    read_files.append(source)
            print("Read:", ", ".join(read_files) or "nothing")
            return
        for number, score in searched.found[:top]:
            found.append((number, f"{score:.3f}"))
    elif several:
        for number, score in several_search(options, passages, allowed)[:top]:
            found.append((number, f"{score:.3f}"))
    elif options.change:
        changed = changed_search(options, passages, allowed)
        listed = cut(changed) if options.cut else changed[:top]
        for number, score in listed:
            found.append((number, f"{score:.{digits}f}"))
    elif options.rerank:
        # E5 finds the first RERANK_DEPTH passages; the reranker reads the
        # question with each of them and sorts them again.
        by_meaning = meaning_search(options, passages, allowed, RERANK_DEPTH)
        reranker = load_reranker()
        reranked = rerank(
            reranker,
            options.question,
            [(number, passages[number - 1]) for number, _ in by_meaning],
        )
        if newest:
            reranked = newest_found(
                options.question, passages, reranked, reranker
            )
        best = reranked[0][1] if reranked else 0.0
        # With --cut, the scores decide how many: --top does not count.
        listed = cut(reranked) if options.cut else reranked[:top]
        for number, score in listed:
            found.append((number, f"{score:.{digits}f}"))
    elif options.bm25:
        scored = build_bm25(passages)
        for number, score in bm25_search(
            scored, options.question, k=top, allowed=allowed
        ):
            found.append((number, f"{score:.2f}"))
    else:
        index = build_index(passages)
        for number, shared in search(
            index, options.question, k=top, allowed=allowed
        ):
            word = "word" if shared == 1 else "words"
            found.append((number, f"{shared} {word}"))
    # --decline needs --rerank, so the reranker and its best score are
    # set above.
    if decline and reranker is not None:
        shown = print_declined(options, passages, found, reranker, best)
        remember(options, history, typed, shown)
        return
    if options.cut and not found:
        # Even the best passage scored below the floor: nothing the
        # documents hold answers the question, so no model is asked.
        shown = (
            f"No passage scored {FLOOR:g} or more: nothing in the "
            "documents answers this question."
        )
        print(shown)
        remember(options, history, typed, shown)
        return
    if options.command == "search":
        for number, closeness in found:
            passage = passages[number - 1]
            meta = passage.meta
            tags = f"{meta.access:<6}  {meta.date or 'no date':<10}"
            where = f"{passage.source}, {passage.heading}"
            print(f"{number:>3}  {closeness:<7}  {tags}  {where}")
        return

    context = arranged(options, passages, found, reranker)
    if place == PLACE_BOTH:
        context = with_rows(options, context)
    if options.command == "ask" and options.check:
        shown = print_checked(options, context)
        remember(options, history, typed, shown)
        return
    answer = answerer(
        options.local, provider=provider, server=options.server
    )(options.question, context)
    print(answer)
    print()
    print("Sources:", ", ".join(cited_sources(answer, context)) or "none")
    remember(options, history, typed, answer)


def remember(
    options: argparse.Namespace,
    history: list[dict[str, str]],
    typed: str,
    shown: str,
) -> None:
    """ask --history: add the customer's own words and the reply they saw
    to the chat file. search answers nothing, so it adds nothing."""
    if options.command == "ask" and options.history:
        save_turn(options.history, history, typed, shown)


def checked_answer(
    options: argparse.Namespace, context: list[Passage]
) -> str:
    """Ask for each fact's exact words, check every claim against the
    passages, print each claim's verdict and the words found, and return
    the answer that is left: the claims that passed, or I don't know."""
    from docqa.citations import check_answer, claim_text

    answer = answerer(
        options.local, QUOTED_INSTRUCTION, server=options.server
    )(options.question, context)
    checked = check_answer(answer, context)
    for claim, found in checked.claims:
        print(f"{found.said}: {claim_text(claim)}")
        if found.words:
            source = context[found.number - 1].source
            print(f'  [{found.number}] {source}: "{found.words}"')
    if checked.claims:
        print()
    return checked.shown


def print_checked(options: argparse.Namespace, context: list[Passage]) -> str:
    """Print each claim's verdict, then the checked answer and its
    sources, and return the checked answer."""
    shown = checked_answer(options, context)
    print(shown)
    print()
    print("Sources:", ", ".join(cited_sources(shown, context)) or "none")
    return shown


def print_declined(
    options: argparse.Namespace,
    passages: list[Passage],
    found: list[tuple[int, str]],
    reranker: CrossEncoder,
    best: float,
) -> str:
    """Answer as ask does, or not at all when nothing scored the floor,
    and print the reply --decline gives: its kind and why when it is not
    an answer, the reply, then the files it read or cites. Return the
    reply."""
    from docqa.declines import (
        ANSWERED,
        NO_ANSWER,
        NOT_USED,
        NOTHING_FOUND,
        kind_of,
        reply,
    )

    context = arranged(options, passages, found, reranker)
    answer = ""
    if kind_of(answer, best) != NOTHING_FOUND:
        if options.check:
            answer = checked_answer(options, context)
        else:
            answer = answerer(options.local, server=options.server)(
                options.question, context
            )
    replied = reply(
        options.question, answer, best, context, scores_of(reranker)
    )
    declined_by = "the check" if options.check else "the model"
    why = {
        NOTHING_FOUND: f"the best passage scores {best:.4f}, under "
        f"{FLOOR:g}; no model was asked",
        NO_ANSWER: f"{declined_by} declined, and the best passage scores "
        f"{best:.4f}, under {LIKELY:g}",
        NOT_USED: f"{declined_by} declined, but the best passage scores "
        f"{best:.4f}",
    }
    if replied.kind != ANSWERED:
        print(f"{replied.kind}: {why[replied.kind]}")
    print(replied.text)
    if replied.kind == NOTHING_FOUND:
        return replied.text
    print()
    if replied.kind == NO_ANSWER:
        files = list(dict.fromkeys(passage.source for passage in context))
        print("Read:", ", ".join(files))
        return replied.text
    print(
        "Sources:", ", ".join(cited_sources(replied.text, context)) or "none"
    )
    return replied.text


def scores_of(
    reranker: CrossEncoder,
) -> Callable[[list[tuple[str, str]]], list[float]]:
    """The reranker's scores for (question, text) pairs, as numbers."""

    def score(pairs: list[tuple[str, str]]) -> list[float]:
        return [float(value) for value in reranker.predict(pairs)]

    return score
