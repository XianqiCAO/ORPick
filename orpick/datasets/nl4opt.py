"""Read the original NL4Opt generation JSONL without exposing gold to a model.

The official rows are ``{problem_id: record}``, not flattened examples.  The
default selection is the first nonempty row, before any model output exists.
Only evaluation code should call :func:`reference_problem`.
"""
import hashlib
import json
from pathlib import Path


OFFICIAL_COMMIT = "49f1e0d66b7fdcd33305a7f281c2a7c13f5620ea"
OFFICIAL_TEST_SHA256 = "2a4a20a11935aacc99068ee4207d5265f15c0b387d4720c548c196d8ff2fcf5b"
FIRST_PROBLEM_ID = "1117636837"
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data/nl4opt/test.jsonl"


def _read(path, problem_id=None):
    path = Path(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    source = {"sha256": digest, "filename": path.name}
    manifest = path.with_name("source.json")
    if manifest.exists():
        provenance = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(provenance, dict) or provenance.get("sha256") != digest:
            raise ValueError("NL4Opt data does not match source.json sha256")
        # Allowlist provenance fields; arbitrary manifest content is not model input.
        source.update({k: provenance[k] for k in
                       ("dataset", "repository", "commit", "url", "license")
                       if k in provenance})
    wanted = None if problem_id is None else str(problem_id)
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or len(row) != 1:
            raise ValueError(f"NL4Opt line {line_number} must contain one ID/record pair")
        identifier, record = next(iter(row.items()))
        if wanted is not None and identifier != wanted:
            continue
        if not isinstance(record, dict) or not isinstance(record.get("document"), str):
            raise ValueError(f"NL4Opt problem {identifier} has no text document")
        source["line_number"] = line_number
        return identifier, record, source
    raise KeyError(f"NL4Opt problem not found: {wanted!r}")


def public_problem(path, problem_id=None):
    """Return only the ID, natural-language document, and source provenance."""
    identifier, record, source = _read(path, problem_id)
    return {"problem_id": identifier, "document": record["document"], "source": source}


def reference_problem(path, problem_id):
    """Return the unchanged inner gold record, for independent evaluation only."""
    if problem_id is None:
        raise ValueError("Reference access requires the selected public problem ID")
    return _read(path, problem_id)[1]
