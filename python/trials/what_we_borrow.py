"""Which packages does DocQA borrow, how many of our files use each one, and
what does each one bring with it? Nothing is imported or run: the answers come
from pyproject.toml, uv.lock and the import lines in src/.

    uv run python trials/what_we_borrow.py

--where NAME lists the files that use one package."""

import argparse
import ast
import sys
import tomllib
from pathlib import Path

PROJECT = Path(__file__).parents[1]
# A few packages are imported under another name than they are installed.
IMPORTED_AS = {
    "google-genai": "google.genai",
    "pillow": "PIL",
    "python-dotenv": "dotenv",
    "scikit-learn": "sklearn",
}


def needs(lock: str) -> dict[str, set[str]]:
    """From the text of uv.lock: every package, and the packages it needs."""
    found: dict[str, set[str]] = {}
    for package in tomllib.loads(lock)["package"]:
        wanted = [*package.get("dependencies", [])]
        # The lock file lists an extra, such as psycopg[binary], only when
        # somebody asked for it.
        for extra in package.get("optional-dependencies", {}).values():
            wanted += extra
        names = {item["name"] for item in wanted}
        found.setdefault(package["name"], set()).update(names)
    return found


def brought_by(name: str, needed: dict[str, set[str]]) -> set[str]:
    """Every package that comes with this one: what it needs, what those
    need, and so on."""
    found: set[str] = set()
    waiting = [name]
    while waiting:
        for other in needed[waiting.pop()] - found:
            found.add(other)
            waiting.append(other)
    return found


def imports(code: str) -> set[str]:
    """The modules that a file imports: `from google import genai` gives
    google and google.genai."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            found |= {item.name for item in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{item.name}" for item in node.names}
    return found


def module_of(package: str) -> str:
    return IMPORTED_AS.get(package, package.replace("-", "_"))


def uses(modules: set[str], package: str) -> bool:
    """True when one of the modules is this package or a part of it."""
    name = module_of(package)
    return any(
        module == name or module.startswith(f"{name}.") for module in modules
    )


def files_using(package: str, files: dict[str, set[str]]) -> list[str]:
    return [name for name, modules in files.items() if uses(modules, package)]


def not_named(files: dict[str, set[str]], named: set[str]) -> set[str]:
    """Packages that our files import and pyproject.toml does not name. They
    are here only because another package brings them."""
    ours = {"docqa", "__future__"} | set(sys.stdlib_module_names)
    return {
        module.split(".")[0]
        for modules in files.values()
        for module in modules
        if module.split(".")[0] not in ours
        # "google" alone is a shelf that several packages share.
        and module != "google"
        and not any(uses({module}, package) for package in named)
    }


def our_files() -> dict[str, set[str]]:
    """Every file in src/ with the modules it imports."""
    return {
        path.name: imports(path.read_text(encoding="utf-8"))
        for path in sorted((PROJECT / "src").rglob("*.py"))
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--where", metavar="NAME")
    options = parser.parse_args()

    needed = needs((PROJECT / "uv.lock").read_text(encoding="utf-8"))
    files = our_files()
    # In the lock file, DocQA is a package like the others.
    named = needed["docqa"]
    if options.where:
        print("\n".join(files_using(options.where, files)))
        return

    print(f"{len(named)} packages named in pyproject.toml")
    print(f"{len(brought_by('docqa', needed))} with everything they bring")
    print(f"\n{'':24}{'our files':>9}{'brings':>9}")
    rows = [
        (len(files_using(name, files)), len(brought_by(name, needed)), name)
        for name in named
    ]
    for used, brings, name in sorted(rows, key=lambda row: (-row[0], row[2])):
        print(f"{name:24}{used:9}{brings:9}")
    hidden = sorted(not_named(files, named))
    print(f"\nimported, but not named: {', '.join(hidden) or 'none'}")


if __name__ == "__main__":
    main()
