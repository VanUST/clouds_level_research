# PURPOSE: Build the read-only provenance registry of every artifact in experiments/v2: the
#          producing script taken from that script's own INPUTS/OUTPUTS header, the declared
#          inputs with an existence check and a digest, the declared parameters and selection
#          rules the artifact itself stores, an explicit provenance status, and the systematic
#          gaps. The registry is the machine-readable base for the next step: checking that
#          every number in docs/research/ resolves to a field of an artifact.
# INPUTS: experiments/v2/** (artifacts: *.json, *.npz, *.png; scripts: *.py with the project
#         header); every *.py of src/, experiments/, tools/ as a candidate producer; the
#         declared inputs, read where the header points (repo paths and ~/... paths).
# OUTPUTS: docs/research/artifacts-provenance.json (the registry; no other file is written).
# KEYWORDS: provenance, registry, artifacts, inputs, hashes, selection, gaps, read_only
"""Build the provenance registry of experiments/v2 without touching any artifact.

Read-only by construction: the only file this program writes is the registry named by --out.
Every fact about an artifact comes from the file itself or from the INPUTS/OUTPUTS header of
the scripts that declare it; nothing is inferred from a file's name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = REPO / "experiments" / "v2"
DEFAULT_OUT = REPO / "docs" / "research" / "artifacts-provenance.json"

SCHEMA = "clouds.artifact-provenance/1"

# A file above this size is identified by its head and its size, not by a full content hash:
# the raw archive and the snapshots reach tens of GB and are inputs, not deliverables.
FULL_HASH_MAX_BYTES = 256 * 1024 * 1024
HEAD_BYTES = 1024 * 1024
# A declared directory is hashed by the content of its files while that stays affordable;
# above this budget (or this many entries) only a listing digest is recorded, and the artifact
# is marked as not fully hashed instead of pretending otherwise.
DIR_CONTENT_BUDGET = 512 * 1024 * 1024
DIR_CONTENT_MAX_ENTRIES = 2000
CONTENT_DIGEST_KINDS = ("sha256", "dir-sha256", "glob-sha256")

HEADER_FIELDS = ("PURPOSE", "INPUTS", "OUTPUTS", "KEYWORDS", "CONTRACT", "ASSUMPTIONS", "NOTES")
REPO_PREFIXES = ("experiments/", "docs/", "src/", "tools/", "archive/")

# The containers the project's artifacts use to keep declared parameters and the reachable
# rules of selection. Discovered from the artifacts themselves (see method.parameters).
PARAM_CONTAINERS = {
    "declared", "params", "parameters", "thresholds", "constants", "config", "gates", "seed",
    "window", "cadence_s", "mask", "ring_px", "rings_px", "sectors", "near_px", "tracker", "nuisance",
    "detrend_window_frames", "detrend_window_minutes",
}
SELECTION_CONTAINERS = {"selection", "selection_summary", "population"}
DENOMINATOR_CONTAINERS = {"counts", "population", "selection_summary"}
RULE_RE = re.compile(r"(rule|select|filter|threshold|criteria|null|min_|max_|range|share|cut|limit|tol)", re.I)
EXECUTION_KEYS = {
    "command", "cmd", "argv", "cwd", "workdir", "revision", "commit", "git_commit", "git_sha",
    "environment", "env", "versions", "package_versions", "python_version", "interpreter", "seed",
}
EXT_RE = re.compile(r"\.(py|json|npz|png|npy|7z|txt|md|log|zip|yml|yaml|jpg|jpeg|csv)$", re.I)
PATH_HEAD_RE = re.compile(r"^(?:~|\$HOME|\.{0,2}/)?[A-Za-z0-9_./<>*?\[\]{}+-]+")
BRACE_RE = re.compile(r"\{([^{}]*)\}")


# ------------------------------------------------------------------ header declarations
def read_header(path: Path):
    """Return ({field: text}, {field: line_no}) of the leading comment block, or None."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None, None
    collected = []
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            collected.append((number, stripped[1:].strip()))
        elif stripped == "":
            continue
        else:
            break
    fields, starts, current = {}, {}, None
    for number, text in collected:
        match = re.match(r"^([A-Z][A-Z _/-]{2,20}):\s*(.*)$", text)
        if match and match.group(1) in HEADER_FIELDS:
            current = match.group(1)
            fields[current] = match.group(2)
            starts[current] = number
        elif current:
            fields[current] = (fields[current] + " " + text).strip()
    return fields, starts


def split_top(text: str):
    """Split a declared list on ',' and ';' outside parentheses and braces."""
    parts, current, paren, brace = [], "", 0, 0
    for char in text:
        if char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
        elif char == "{":
            brace += 1
        elif char == "}":
            brace = max(0, brace - 1)
        if char in ",;" and paren == 0 and brace == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    if current.strip():
        parts.append(current)
    out = []
    for part in parts:
        out.extend(re.split(r"\s\+\s", part))
    return [item.strip() for item in out if item.strip()]


def expand_braces(token: str):
    match = BRACE_RE.search(token)
    if not match:
        return [token]
    out = []
    for choice in match.group(1).split(","):
        out.extend(expand_braces(token[: match.start()] + choice + token[match.end():]))
    return out


def declared_tokens(block: str, base_dir: Path):
    """Path-like tokens of one declared header field, with the directory each resolves against.

    A token that carries no '/' inherits the directory of the token before it ("src/cbh/x.py,
    y.py" means src/cbh/y.py); a token relative to the script resolves against the script's own
    directory. Nothing is matched on a name alone.
    """
    out = []
    last_dir = None
    for segment in split_top(block):
        head = re.split(r"\s*\(|\s+[a-z]{3,}\s", segment, maxsplit=1)[0].strip().strip("`").strip()
        # a brace group carries its own commas ("static_{median,std}.png"): expand the whole
        # head first, then read each candidate as a path
        candidates = []
        for expanded in expand_braces(head):
            match = PATH_HEAD_RE.match(expanded.strip())
            if not match:
                continue
            token = match.group(0).rstrip(".,;")
            if "/" not in token and not EXT_RE.search(token):
                continue
            candidates.append(token)
        for token in candidates:
            if token.startswith(("~", "$HOME", "/")):
                out.append((token.replace("$HOME", "~"), None))
                last_dir = None
            elif "/" in token:
                out.append((token, REPO))
                last_dir = (REPO / token).parent
            else:
                base = last_dir if last_dir is not None else base_dir
                out.append((token, base))
                last_dir = base
    # dedupe while keeping the declared order
    seen, unique = set(), []
    for token, base in out:
        key = (token, None if base is None else str(base))
        if key in seen:
            continue
        seen.add(key)
        unique.append((token, base))
    return unique


def output_patterns(script: Path, tokens):
    """Regexes on repo-relative paths, one per declared output token."""
    patterns = []
    base_dir = script.parent
    for token, base in tokens:
        if token.startswith(("~", "/")):
            continue
        if base is None:
            base = REPO
        target = (base / token).resolve() if not Path(token).is_absolute() else Path(token)
        try:
            rel = target.relative_to(REPO).as_posix()
        except ValueError:
            continue
        if not rel.startswith(REPO_PREFIXES):
            continue
        rendered = re.escape(rel)
        rendered = re.sub(r"<[^>]*>", "[^/]+", rendered)      # <day>, <cam>
        rendered = rendered.replace(r"\*\*", ".*").replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
        patterns.append((token, re.compile("^" + rendered + "$")))
    return patterns


# ------------------------------------------------------------------ digests
class Digests:
    """Content digests memoised per absolute path: one run hashes each file once."""

    def __init__(self):
        self._cache = {}

    def file(self, path: Path):
        key = ("file", str(path))
        if key not in self._cache:
            size = path.stat().st_size
            digest = hashlib.sha256()
            if size <= FULL_HASH_MAX_BYTES:
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                self._cache[key] = {"kind": "sha256", "value": digest.hexdigest(), "bytes": size}
            else:
                with path.open("rb") as handle:
                    digest.update(handle.read(HEAD_BYTES))
                self._cache[key] = {
                    "kind": "head-%dMiB+size" % (HEAD_BYTES // (1024 * 1024)),
                    "value": digest.hexdigest(),
                    "bytes": size,
                    "note": "file above the full-hash limit: head and size identify it, the content is not hashed",
                }
        return self._cache[key]

    def directory(self, path: Path):
        key = ("dir", str(path))
        if key not in self._cache:
            children = sorted(path.iterdir(), key=lambda item: item.name)
            files, total = [], 0
            for child in children:
                try:
                    if child.is_file():
                        files.append(child)
                        total += child.stat().st_size
                except OSError:
                    pass
            if files and len(files) == len(children) and len(files) <= DIR_CONTENT_MAX_ENTRIES and total <= DIR_CONTENT_BUDGET:
                lines = ["%s\t%s" % (child.name, self.file(child)["value"]) for child in files]
                self._cache[key] = {
                    "kind": "dir-sha256",
                    "value": hashlib.sha256("\n".join(lines).encode("utf-8", "replace")).hexdigest(),
                    "entries": len(children),
                    "bytes": total,
                    "note": "каталог идентифицирован хешами содержимого всех файлов",
                }
            else:
                lines = ["%s\t%d" % (child.name, child.stat().st_size if child.is_file() else 0) for child in children]
                self._cache[key] = {
                    "kind": "listing",
                    "value": hashlib.sha256("\n".join(lines).encode("utf-8", "replace")).hexdigest(),
                    "entries": len(children),
                    "bytes": sum(child.stat().st_size for child in files),
                    "note": ("каталог идентифицирован списком (имя, размер): %d элементов, %.1f ГиБ — хеш содержимого превысил бы бюджет"
                             % (len(children), total / (1024 ** 3))),
                }
        return self._cache[key]

    def glob(self, pattern: str):
        matches = sorted(Path(p) for p in __import__("glob").glob(pattern, recursive=True))
        if not matches:
            return None, []
        per_file, kinds, total = [], set(), 0
        for path in matches:
            if path.is_dir():
                digest = self.directory(path)
                per_file.append("%s\t%s" % (path, digest["value"]))
                kinds.add(digest["kind"])
            else:
                digest = self.file(path)
                per_file.append("%s\t%s" % (path, digest["value"]))
                kinds.add(digest["kind"])
                total += digest.get("bytes", 0)
        digest = hashlib.sha256("\n".join(per_file).encode("utf-8", "replace")).hexdigest()
        kind = "glob-sha256" if kinds == {"sha256"} else "glob-mixed(" + "+".join(sorted(kinds)) + ")"
        return {"kind": kind, "value": digest, "matches": len(matches), "bytes": total}, matches


def dir_label(path: Path):
    """Render a path the way the declarations render it: '~/...' or repo-relative."""
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        pass
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_input(token: str, base_dir: Path, digests: Digests):
    """Resolve one declared input token: existence, kind and digest. Never guesses a value."""
    entry = {
        "declared": token,
        "resolved": None,
        "exists": False,
        "kind": "absent",
        "size_bytes": None,
        "digest": None,
        "note": None,
    }
    expanded = token.replace("$HOME", "~")
    if expanded.startswith("~"):
        path = Path(os.path.expanduser(expanded))
        entry["resolved"] = "~/" + path.relative_to(Path.home()).as_posix() if str(path).startswith(str(Path.home())) else path.as_posix()
    elif expanded.startswith("/"):
        path = Path(expanded)
        entry["resolved"] = path.as_posix()
    else:
        path = (base_dir or REPO) / expanded
        entry["resolved"] = dir_label(path)
    pattern = re.sub(r"<[^>]*>", "*", str(path))
    has_glob = any(ch in pattern for ch in "*?[")
    if has_glob:
        digest, matches = digests.glob(pattern)
        entry["kind"] = "glob"
        entry["exists"] = bool(matches)
        entry["matches"] = len(matches)
        entry["digest"] = digest
        entry["sample"] = [dir_label(path) for path in matches[:5]]
        if not matches:
            entry["note"] = "declared glob matched nothing"
        elif len(matches) == 1 and matches[0].is_file():
            only = matches[0]
            entry["kind"] = "file"
            entry["size_bytes"] = only.stat().st_size
            entry["digest"] = digests.file(only)
        return entry
    if not path.exists():
        entry["note"] = "declared path is absent from this machine"
        parent, name = path.parent, path.name
        if parent.is_dir():
            stem = name.rsplit(".", 1)[0]
            siblings = sorted(
                dir_label(child)
                for child in parent.iterdir()
                if child.name.startswith(stem) and child.name != name
            )
            if siblings:
                entry["near_matches"] = siblings[:3]
                entry["note"] += "; рядом лежат файлы с тем же началом имени"
        return entry
    if path.is_dir():
        entry["kind"] = "directory"
        entry["digest"] = digests.directory(path)
        entry["exists"] = True
        entry["size_bytes"] = entry["digest"]["bytes"]
        return entry
    entry["kind"] = "file"
    entry["exists"] = True
    entry["size_bytes"] = path.stat().st_size
    entry["digest"] = digests.file(path)
    return entry


# ------------------------------------------------------------------ parameters and rules
def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_value(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def preview(value, limit=240):
    if isinstance(value, dict) and value and all(not isinstance(item, dict) for item in value.values()):
        shown, parts = 0, []
        for key, item in value.items():
            parts.append("%s=%s" % (key, canonical(item)))
            shown += 1
            if len(", ".join(parts)) > limit:
                break
        text = "{" + ", ".join(parts) + ("...}" if shown < len(value) else "}")
    elif isinstance(value, dict):
        keys = [str(key) for key in list(value)[:8]]
        text = "{" + str(len(value)) + " keys: " + ", ".join(keys) + ("..." if len(value) > 8 else "") + "}"
    elif isinstance(value, list):
        text = "[" + str(len(value)) + " items: " + canonical(value[:3]) + ("..." if len(value) > 3 else "") + "]"
    else:
        text = canonical(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def flat_scalar_block(value):
    """A dict whose values are all scalars or lists of scalars: a block that could hold parameters."""
    if not isinstance(value, dict) or not value:
        return False
    for item in value.values():
        if isinstance(item, dict):
            return False
        if isinstance(item, list) and any(isinstance(element, (dict, list)) for element in item):
            return False
    return True


def collect_parameters(document):
    """Declared parameters and selection rules, read from the containers the artifact stores."""
    params, rules, denominators, unlisted = [], [], [], []
    if not isinstance(document, dict):
        return params, rules, denominators, unlisted

    def add(bucket, pointer, value):
        bucket.append({"pointer": pointer, "digest": digest_value(value), "preview": preview(value)})

    for key, value in document.items():
        if key in PARAM_CONTAINERS:
            add(params, "/" + key, value)
            if isinstance(value, dict):
                nested = value.get("selection")
                if isinstance(nested, dict):
                    add(rules, "/%s/selection" % key, nested)
                for sub_key, sub_value in value.items():
                    if sub_key == "selection":
                        continue
                    if RULE_RE.search(sub_key) and not isinstance(sub_value, (dict, list)):
                        add(rules, "/%s/%s" % (key, sub_key), sub_value)
                    elif RULE_RE.search(sub_key) and isinstance(sub_value, (dict, list)):
                        add(rules, "/%s/%s" % (key, sub_key), sub_value)
        if key in SELECTION_CONTAINERS:
            add(rules, "/" + key, value)
        if key in DENOMINATOR_CONTAINERS:
            add(denominators, "/" + key, value)
    # a rule stored as a whole container even when its name is not in the list
    for key, value in document.items():
        if key in PARAM_CONTAINERS or key in SELECTION_CONTAINERS:
            continue
        if RULE_RE.search(key) and isinstance(value, (dict, list)):
            add(rules, "/" + key, value)
    # blocks that look like parameters but carry no declared role: named, not counted as parameters
    for key, value in document.items():
        if key in PARAM_CONTAINERS or key in SELECTION_CONTAINERS or key in DENOMINATOR_CONTAINERS:
            continue
        if flat_scalar_block(value):
            add(unlisted, "/" + key, value)
    return params, rules, denominators, unlisted


def execution_context(document, budget=200000):
    """Which artifacts store the command, cwd, revision or environment of their own run."""
    found = set()
    stack = [document]
    visited = 0
    while stack and visited < budget:
        node = stack.pop()
        visited += 1
        if isinstance(node, dict):
            for key, value in node.items():
                name = str(key).lower()
                if name in EXECUTION_KEYS:
                    found.add(name)
                if isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(node, list):
            for value in node:
                if isinstance(value, (dict, list)):
                    stack.append(value)
    return sorted(found)


def mention_index(names, scripts_root=REPO):
    """Where the basenames of undeclared artifacts appear in code: evidence of a gap, not a producer."""
    wanted = set(names)
    index = {}
    if not wanted:
        return index
    for path in sorted(scripts_root.rglob("*.py")):
        parts = path.relative_to(REPO).parts
        if any(part in (".git", ".venv", "__pycache__", "node_modules", ".dsh") for part in parts):
            continue
        if parts[0] == "archive":
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            for name in wanted:
                if name in line:
                    index.setdefault(name, []).append({
                        "script": path.relative_to(REPO).as_posix(),
                        "line": number,
                        "text": line.strip()[:160],
                    })
    return {name: hits[:5] for name, hits in sorted(index.items())}


# ------------------------------------------------------------------ artifact inspection
def npz_fields(path: Path):
    try:
        with zipfile.ZipFile(path) as archive:
            names = sorted(
                (name[:-4] if name.endswith(".npy") else name) for name in archive.namelist()
            )
            return names, None
    except Exception as error:  # noqa: BLE001 - the reason is recorded, not swallowed
        return [], str(error)


def inspect_artifact(path: Path, rel: str, digests: Digests):
    digest = digests.file(path)
    record = {
        "path": rel,
        "kind": path.suffix.lstrip(".").lower(),
        "size_bytes": path.stat().st_size,
        "sha256": digest["value"],
        "digest_kind": digest["kind"],
        "stored_fields": [],
        "stored_fields_note": None,
        "params": {"present": False, "entries": [], "missing_reason": None},
        "selection": {"rules": [], "denominators": [], "present": False, "missing_reason": None},
        "execution_context_keys": [],
        "declared_inputs": [],
        "inputs_from": None,
        "undeclared_mentions": None,
        "producers": [],
        "producer": None,
        "status": None,
        "missing": [],
        "weak_digests": [],
    }
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:  # noqa: BLE001
            record["stored_fields_note"] = "JSON не разбирается: %s" % error
            record["missing"].append("content: JSON не разбирается, поля не читаются")
            return record, None
        if isinstance(document, dict):
            record["stored_fields"] = list(document.keys())
        elif isinstance(document, list):
            record["stored_fields"] = ["<list of %d>" % len(document)]
        params, rules, denominators, unlisted = collect_parameters(document)
        record["params"] = {
            "present": bool(params),
            "entries": params,
            "unlisted_scalar_blocks": unlisted,
            "missing_reason": None if params else (
                "в артефакте нет контейнера объявленных параметров"
                + ("; плоские блоки со скалярами: " + ", ".join(item["pointer"].lstrip("/") for item in unlisted)
                   if unlisted else "")
            ),
        }
        record["selection"] = {
            "rules": rules,
            "denominators": denominators,
            "present": bool(rules),
            "missing_reason": None if rules else "в артефакте нет правила отбора и нет знаменателя",
        }
        record["execution_context_keys"] = execution_context(document)
        return record, document
    if suffix == ".npz":
        names, error = npz_fields(path)
        record["stored_fields"] = names
        record["stored_fields_note"] = (
            "NPZ: перечислены имена массивов; объявленных параметров и правил отбора внутри нет"
            if not error else "NPZ не читается: %s" % error
        )
        record["params"]["missing_reason"] = "NPZ не хранит объявленных параметров"
        record["selection"]["missing_reason"] = "NPZ не хранит правила отбора"
        return record, None
    if suffix == ".png":
        record["stored_fields_note"] = (
            "рисунок: полей нет; происхождение берётся из объявленных входов и параметров скрипта"
        )
        record["params"]["missing_reason"] = "рисунок не хранит параметров"
        record["selection"]["missing_reason"] = "рисунок не хранит правила отбора"
        return record, None
    record["stored_fields_note"] = "неизвестный тип артефакта: поля не читаются"
    record["params"]["missing_reason"] = "неизвестный тип артефакта"
    record["selection"]["missing_reason"] = "неизвестный тип артефакта"
    return record, None


# ------------------------------------------------------------------ main
def main(argv=None):
    parser = argparse.ArgumentParser(prog="provenance_registry.py", description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="registry path (default: %(default)s)")
    parser.add_argument("--root", default=str(ARTIFACT_ROOT), help="artifact root (default: %(default)s)")
    args = parser.parse_args(argv)
    out_path = Path(args.out).resolve()
    root = Path(args.root).resolve()

    digests = Digests()

    scripts = []
    for path in sorted(REPO.rglob("*.py")):
        parts = path.relative_to(REPO).parts
        if any(part in (".git", ".venv", "__pycache__", "node_modules", ".dsh") for part in parts):
            continue
        if parts[0] == "archive":
            continue
        fields, starts = read_header(path)
        rel = path.relative_to(REPO).as_posix()
        if not fields or "OUTPUTS" not in fields:
            scripts.append({"path": rel, "has_header": bool(fields), "declares_outputs": False,
                            "declared_inputs": [], "declared_outputs": [], "output_patterns": []})
            continue
        outputs = declared_tokens(fields.get("OUTPUTS", ""), path.parent)
        inputs = declared_tokens(fields.get("INPUTS", ""), path.parent)
        scripts.append({
            "path": rel,
            "sha256": digests.file(path)["value"],
            "has_header": True,
            "declares_outputs": True,
            "header_outputs_line": starts.get("OUTPUTS"),
            "header_inputs_line": starts.get("INPUTS"),
            "declared_outputs": [token for token, _ in outputs],
            "declared_inputs": [token for token, _ in inputs],
            "output_patterns": output_patterns(path, outputs),
            "input_tokens": inputs,
        })

    artifacts = []
    skipped = {"scripts": 0, "bytecode": 0}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name != "__pycache__")
        if Path(dirpath).name == "__pycache__":
            continue
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix == ".py":
                skipped["scripts"] += 1
                continue
            if path.suffix == ".pyc":
                skipped["bytecode"] += 1
                continue
            rel = path.relative_to(REPO).as_posix()
            record, document = inspect_artifact(path, rel, digests)
            artifacts.append(record)
    # bytecode is pruned with the directory; count it so the exclusion is visible, not silent
    pycache = root / "__pycache__"
    if pycache.is_dir():
        skipped["bytecode"] = len(list(pycache.glob("*.pyc")))

    producers_by_pattern = []
    for script in scripts:
        for token, pattern in script.get("output_patterns", []):
            producers_by_pattern.append((script["path"], token, pattern))

    for record in artifacts:
        for script_path, token, pattern in producers_by_pattern:
            if pattern.match(record["path"]):
                source = next(item for item in scripts if item.get("path") == script_path)
                record["producers"].append({
                    "script": script_path,
                    "declared_output": token,
                    "outputs_header_line": source.get("header_outputs_line"),
                })
        if len(record["producers"]) == 1:
            record["producer"] = record["producers"][0]["script"]
        producer = record["producer"]
        if producer is None:
            if record["producers"]:
                record["missing"].append(
                    "producer: путь объявлен %d скриптами, единственный производитель не определён"
                    % len(record["producers"])
                )
            else:
                record["missing"].append(
                    "producer: ни один скрипт не объявляет этот путь в шапке OUTPUTS"
                )
            record["status"] = "отсутствует" if not record["producers"] else "частичное"
        else:
            script = next(item for item in scripts if item.get("path") == producer)
            record["inputs_from"] = {
                "script": producer,
                "header_field": "INPUTS",
                "header_line": script.get("header_inputs_line"),
                "rule": "входы объявлены шапкой INPUTS самого производящего скрипта",
            }
            for token, base in script.get("input_tokens", []):
                record["declared_inputs"].append(resolve_input(token, base or REPO, digests))
            if not record["declared_inputs"]:
                record["missing"].append("inputs: производящий скрипт не объявляет входов")
        for entry in record["declared_inputs"]:
            if not entry["exists"]:
                record["missing"].append("inputs: %s не найден" % entry["declared"])
            elif entry["digest"] is None or entry["digest"].get("kind") not in CONTENT_DIGEST_KINDS:
                kind = None if entry["digest"] is None else entry["digest"].get("kind")
                record["weak_digests"].append({"declared": entry["declared"], "digest_kind": kind})
                record["missing"].append(
                    "inputs: %s подтверждён только «%s», а не хешем содержимого" % (entry["declared"], kind)
                )
        if record["status"] != "отсутствует":
            if not record["params"]["present"]:
                record["missing"].append(
                    "params: %s" % (record["params"]["missing_reason"] or "объявленные параметры не найдены")
                )
            if not record["selection"]["present"]:
                record["missing"].append(
                    "selection: %s" % (record["selection"]["missing_reason"] or "правило отбора не найдено")
                )
            record["status"] = "полное" if not record["missing"] else "частичное"

    unproduced = [record["path"] for record in artifacts if not record["producers"]]
    mentions = mention_index([Path(path).name for path in unproduced])
    for record in artifacts:
        record["undeclared_mentions"] = mentions.get(Path(record["path"]).name) if not record["producers"] else None

    # ------------------------------------------------------------------ summary
    by_status = {"полное": 0, "частичное": 0, "отсутствует": 0}
    for record in artifacts:
        by_status[record["status"]] = by_status.get(record["status"], 0) + 1
    by_kind = {}
    for record in artifacts:
        by_kind[record["kind"]] = by_kind.get(record["kind"], 0) + 1

    def paths_where(predicate):
        return [record["path"] for record in artifacts if predicate(record)]

    def count_where(predicate):
        return sum(1 for record in artifacts if predicate(record))

    gaps = []
    def gap(code, explanation, predicate):
        selected = paths_where(predicate)
        if selected:
            gaps.append({"code": code, "artifacts": len(selected), "explanation": explanation,
                         "paths": selected})

    gap("producer_not_declared", "ни один скрипт не объявляет этот путь в шапке OUTPUTS",
        lambda record: not record["producers"])
    gap("producer_ambiguous", "путь объявлен несколькими скриптами",
        lambda record: len(record["producers"]) > 1)
    gap("no_declared_inputs", "у производящего скрипта шапка INPUTS пуста",
        lambda record: record["producer"] is not None and not record["declared_inputs"])
    gap("input_absent", "объявленный вход на этой машине отсутствует",
        lambda record: any(not entry["exists"] for entry in record["declared_inputs"]))
    gap("input_digest_not_content", "вход подтверждён листингом каталога, а не хешем содержимого",
        lambda record: bool(record["weak_digests"]))
    gap("params_not_stored", "JSON-артефакт не хранит контейнера объявленных параметров",
        lambda record: not record["params"]["present"] and record["status"] != "отсутствует"
        and record["kind"] == "json")
    gap("selection_not_stored", "JSON-артефакт не хранит ни правила отбора, ни знаменателя",
        lambda record: not record["selection"]["present"] and record["status"] != "отсутствует"
        and record["kind"] == "json")
    gap("binary_format_has_no_declarations", "NPZ и рисунки по формату не хранят ни параметров, ни правила отбора",
        lambda record: record["kind"] in ("npz", "png") and record["status"] != "отсутствует"
        and not (record["params"]["present"] and record["selection"]["present"]))
    gap("no_fields", "у артефакта нет читаемых полей (рисунок)",
        lambda record: not record["stored_fields"] and record["kind"] == "png")

    execution = {
        "with_command": paths_where(lambda record: "command" in record["execution_context_keys"] or "argv" in record["execution_context_keys"] or "cmd" in record["execution_context_keys"]),
        "with_cwd": paths_where(lambda record: "cwd" in record["execution_context_keys"] or "workdir" in record["execution_context_keys"]),
        "with_revision": paths_where(lambda record: bool({"revision", "commit", "git_commit", "git_sha"} & set(record["execution_context_keys"]))),
        "with_seed": paths_where(lambda record: "seed" in record["execution_context_keys"]),
        "with_environment": paths_where(lambda record: bool({"environment", "env", "versions", "package_versions", "python_version", "interpreter"} & set(record["execution_context_keys"]))),
    }

    if not execution["with_command"] and not execution["with_cwd"] and not execution["with_revision"]:
        gaps.append({
            "code": "execution_context_not_recorded",
            "artifacts": len(artifacts),
            "explanation": (
                "ни один артефакт не хранит команду, рабочий каталог или ревизию кода своего прогона; "
                "ревизия восстанавливается только по хешу содержимого скрипта в разделе scripts"
            ),
            "paths": [record["path"] for record in artifacts],
        })

    registry = {
        "schema": SCHEMA,
        "generator": {
            "path": Path(__file__).resolve().relative_to(REPO).as_posix(),
            "sha256": digests.file(Path(__file__).resolve())["value"],
            "deterministic": True,
        },
        "method": {
            "read_only": "программа только читает артефакты, скрипты и объявленные входы; пишет единственный файл — этот реестр",
            "artifact_set": (
                "все обычные файлы под experiments/v2, кроме *.py (скрипты с объявлениями, учтены в разделе scripts) "
                "и __pycache__/*.pyc (побочный продукт интерпретатора)"
            ),
            "artifact_set_counts": {"artifacts": len(artifacts), **skipped},
            "producer": (
                "производитель — скрипт, в шапке OUTPUTS которого объявлен путь артефакта; "
                "сопоставление по объявленному пути (подстановки <day>/<cam> и * — как маска), не по имени файла"
            ),
            "inputs": (
                "входы берутся из шапки INPUTS того же скрипта; каждый объявленный вход проверяется на существование "
                "и получает дайджест"
            ),
            "digest_rules": {
                "file": "sha256 содержимого, если размер не больше %d МиБ" % (FULL_HASH_MAX_BYTES // (1024 * 1024)),
                "large_file": "sha256 первых %d МиБ плюс размер" % (HEAD_BYTES // (1024 * 1024)),
                "directory": (
                    "каталог, у которого все элементы — файлы и их суммарный размер не больше %d МиБ при числе элементов не больше %d: "
                    "sha256 хешей содержимого всех файлов (dir-sha256); иначе sha256 отсортированного списка (имя, размер) — listing, "
                    "и вход попадает в missing как не подтверждённый хешем содержимого"
                    % (DIR_CONTENT_BUDGET // (1024 * 1024), DIR_CONTENT_MAX_ENTRIES)
                ),
                "glob": "sha256 отсортированных пар (путь, дайджест каждого совпадения)",
            },
            "parameters": (
                "объявленные параметры: контейнеры " + ", ".join(sorted(PARAM_CONTAINERS)) +
                " верхнего уровня; содержимое каждого фиксируется дайджестом канонического JSON и кратким превью"
            ),
            "selection": (
                "правила отбора: контейнеры " + ", ".join(sorted(SELECTION_CONTAINERS)) +
                " и поля контейнеров параметров, чьё имя отвечает на " + RULE_RE.pattern +
                "; знаменатели (counts/population/selection_summary) фиксируются отдельно как результат применения правила"
            ),
            "status_rules": {
                "полное": "производитель объявлен однозначно, объявлен хотя бы один вход, все входы существуют и имеют дайджест, в артефакте есть параметры и есть правило отбора или знаменатель",
                "частичное": "производитель объявлен, но хотя бы один пункт выше отсутствует; каждый недостающий пункт назван в missing",
                "отсутствует": "путь не объявлен ни одним скриптом в шапке OUTPUTS; проверять нечего, причина названа в missing",
                "weak_digests": "вход с дайджестом слабее хеша содержимого (листинг каталога, голова большого файла) назван в missing и не даёт статус «полное»",
            },
            "determinism": (
                "в реестре нет времени запуска, абсолютных путей рабочего дерева и порядка, зависящего от файловой системы; "
                "все списки отсортированы, JSON сериализован с sort_keys, поэтому повторный прогон даёт побайтово тот же файл"
            ),
        },
        "counts": {
            "artifacts": len(artifacts),
            "scripts_scanned": len(scripts),
            "scripts_with_header": sum(1 for script in scripts if script["has_header"]),
            "scripts_declaring_outputs": sum(1 for script in scripts if script["declares_outputs"]),
        },
        "summary": {
            "by_status": by_status,
            "by_kind": by_kind,
            "producers_declared": count_where(lambda record: bool(record["producers"])),
            "producers_ambiguous": count_where(lambda record: len(record["producers"]) > 1),
            "with_declared_inputs": count_where(lambda record: bool(record["declared_inputs"])),
            "declared_input_entries": sum(len(record["declared_inputs"]) for record in artifacts),
            "inputs_absent": sum(1 for record in artifacts for entry in record["declared_inputs"] if not entry["exists"]),
            "artifacts_with_weak_digest": count_where(lambda record: bool(record["weak_digests"])),
            "with_params": count_where(lambda record: record["params"]["present"]),
            "with_selection_rules": count_where(lambda record: record["selection"]["present"]),
            "execution_context": execution,
            "gaps": gaps,
        },
        "scripts": [
            {key: value for key, value in script.items() if key not in ("output_patterns", "input_tokens")}
            for script in scripts
        ],
        "artifacts": artifacts,
    }
    registry["counts"]["scripts_declaring_outputs"] = sum(
        1 for script in registry["scripts"] if script["declares_outputs"]
    )

    problems = []
    for record in artifacts:
        if not record["path"] or record.get("size_bytes") is None or not record.get("sha256"):
            problems.append("%s: нет пути, размера или SHA-256" % record["path"])
        if record["status"] not in ("полное", "частичное", "отсутствует"):
            problems.append("%s: статус вне трёх объявленных" % record["path"])
        if record["status"] != "отсутствует" and not record["producers"]:
            problems.append("%s: статус при отсутствии производителя" % record["path"])
        for entry in record["declared_inputs"]:
            if entry["exists"] and entry["digest"] is None:
                problems.append("%s: вход %s существует без дайджеста" % (record["path"], entry["declared"]))
    if problems:
        for problem in problems:
            print("SELF-CHECK FAILED: " + problem, file=sys.stderr)
        return 1

    text = json.dumps(registry, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print("registry: %s" % dir_label(out_path))
    print("artifacts: %d  %s" % (len(artifacts), json.dumps(by_status, ensure_ascii=False)))
    print("scripts: %d with header, %d declaring outputs" % (
        registry["counts"]["scripts_with_header"], registry["counts"]["scripts_declaring_outputs"]))
    print("gaps: " + "; ".join("%s=%d" % (gap["code"], gap["artifacts"]) for gap in gaps))
    print("inputs: %d declared entries, %d absent, %d without a content hash" % (
        registry["summary"]["declared_input_entries"], registry["summary"]["inputs_absent"],
        registry["summary"]["artifacts_with_weak_digest"]))
    print("self-check: pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())