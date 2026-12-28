"""The API's contract: its OpenAPI description, saved in the repository as
openapi.json, and a check that a reply keeps to it."""

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

# Where docqa contract reads and writes it, from the python folder: the
# repository's top folder, beside python/, where a client in another
# language finds it too.
CONTRACT = Path("../openapi.json")


def contract_text(description: dict[str, Any]) -> str:
    """The description as openapi.json holds it: two spaces of indent and
    a line break at the end, so a change to it shows as a short diff."""
    return json.dumps(description, indent=2, ensure_ascii=False) + "\n"


def operations_of(description: dict[str, Any]) -> list[str]:
    """One line per operation: its method, path, operationId and every
    status it lists, as docqa contract routes prints them."""
    lines = []
    for path, operations in description["paths"].items():
        for method, operation in operations.items():
            statuses = " ".join(sorted(operation["responses"]))
            name = operation.get("operationId", "")
            lines.append(
                f"{method.upper():<5} {path:<18} {name:<28} {statuses}"
            )
    return lines


def find_operation(
    description: dict[str, Any], operation_id: str
) -> tuple[str, str, dict[str, Any]]:
    """The method, the path and the description of one operation, found
    by its operationId."""
    for path, operations in description["paths"].items():
        for method, operation in operations.items():
            if operation.get("operationId") == operation_id:
                return method.upper(), path, operation
    raise KeyError(f"no operation {operation_id} in the contract")


def reply_problems(
    description: dict[str, Any],
    operation_id: str,
    status: int,
    body: Any,
) -> list[str]:
    """What is wrong with one JSON reply, by the contract: a status the
    operation does not list, or a body its schema refuses. An empty list
    means the reply keeps to the contract."""
    method, path, operation = find_operation(description, operation_id)
    # Keys in JSON are text, so the contract lists "404", never 404.
    response = operation["responses"].get(str(status))
    if response is None:
        listed = ", ".join(operation["responses"])
        return [f"{method} {path} lists no {status}, only {listed}"]
    content = response.get("content", {}).get("application/json")
    if content is None:
        return [f"{method} {path} {status} has no JSON body in the contract"]
    # The schema points into the description ("#/components/schemas/Hit"),
    # so the components go along with it, at the same place.
    schema = {**content["schema"], "components": description["components"]}
    validator = Draft202012Validator(schema)
    problems = []
    for error in validator.iter_errors(body):
        where = "/".join(str(part) for part in error.absolute_path)
        problems.append(f"{where or 'body'}: {error.message}")
    return sorted(problems)
