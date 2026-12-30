"""What the script counts, on a small lock file and on DocQA itself. No
package is imported to count it."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "trials"))

from what_we_borrow import (
    PROJECT,
    brought_by,
    files_using,
    imports,
    needs,
    not_named,
    our_files,
)

LOCK = """
[[package]]
name = "shop"
dependencies = [{ name = "search" }, { name = "web" }]

[[package]]
name = "search"
dependencies = [{ name = "numbers" }, { name = "loop" }]

[[package]]
name = "web"
dependencies = [{ name = "numbers" }]

[package.optional-dependencies]
fast = [{ name = "speed" }]

[[package]]
name = "loop"
dependencies = [{ name = "search" }]

[[package]]
name = "numbers"

[[package]]
name = "speed"
"""


def test_brought_by_follows_every_step_once() -> None:
    needed = needs(LOCK)
    assert brought_by("web", needed) == {"numbers", "speed"}
    # search needs loop, and loop needs search: the walk still ends.
    assert brought_by("shop", needed) == {
        "search",
        "web",
        "numbers",
        "loop",
        "speed",
    }


def test_imports_reads_both_forms_and_no_strings() -> None:
    code = (
        'text = "import numpy"\n'
        "import torch.nn\n"
        "from google import genai\n"
        "def late():\n"
        "    from openai import OpenAI\n"
    )
    assert imports(code) == {
        "torch.nn",
        "google",
        "google.genai",
        "openai",
        "openai.OpenAI",
    }


def test_files_using_knows_the_name_of_the_import() -> None:
    files = {
        "a.py": {"sklearn.linear_model"},
        "b.py": {"sklearnex"},
        "c.py": {"google", "google.genai"},
    }
    assert files_using("scikit-learn", files) == ["a.py"]
    assert files_using("google-genai", files) == ["c.py"]


def test_not_named_leaves_out_python_and_our_own() -> None:
    files = {
        "a.py": {"json", "docqa.search", "openai", "openai.OpenAI"},
        "b.py": {"PIL", "PIL.Image", "google", "google.genai"},
    }
    named = {"openai", "google-genai"}
    assert not_named(files, named) == {"PIL"}
    assert not_named(files, named | {"pillow"}) == set()


def test_docqa_names_every_package_it_imports() -> None:
    needed = needs((PROJECT / "uv.lock").read_text(encoding="utf-8"))
    assert not_named(our_files(), needed["docqa"]) == set()
