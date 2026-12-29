"""Read-only check of a host-coded analysis directory before delivery (D-278, D-279).

Never executes code, opens the network or reads data contents. It reads code and the delivered text through
one inventory that never follows symlinks, so it does not touch unadmitted public data (AGENTS §3). It returns
the files and commands for a clean replay that the host runs itself; only that replay reliably exposes inputs
made by hand. Static findings are leads to fix or justify, and none does not establish reproducibility.
"""
import ast
import datetime
import json
import re
import shlex
import sys
import tomllib
from pathlib import Path, PurePosixPath

# Same selection as the evaluation replay (scripts/eval/process_bench.py code_files); a parity test holds them equal.
COPY_SUFFIXES = {".sh", ".py", ".r", ".R", ".Rmd", ".ipynb", ".txt", ".md", ".json", ".yaml", ".yml", ".toml",
                 ".cfg", ".lock", ".ini"}
OUTPUTS = {"results.json", "ANSWER.md", "REPORT.md"}
HARNESS_FILES = {"TASK.md", "RESEARCHER_POLICY.md", "NOTES.md", "run.json", "events.jsonl", "stderr.log"}
SKIP_DIRS = {"runs", "replay", ".git", "__pycache__", ".home", ".tmp", ".venv", "venv", "node_modules",
             ".python", ".uv-cache", ".bootstrap", ".cache", "site-packages", "renv"}
MAX_BYTES = 1_000_000
CODE_SUFFIXES = {".py", ".R", ".r", ".Rmd", ".sh"}
INTERPRETERS = {".sh": "bash", ".py": "python3", ".R": "Rscript", ".r": "Rscript"}
MANIFEST_PREFIXES = ("requirements", "pyproject.toml", "environment.yml", "environment.yaml", "renv.lock",
                     "DESCRIPTION")
R_BASE = {"base", "stats", "utils", "methods", "graphics", "grDevices", "datasets", "tools", "parallel", "grid",
          "splines", "stats4", "tcltk", "compiler"}
PY_ALIASES = {"sklearn": "scikit-learn", "yaml": "pyyaml", "PIL": "pillow", "cv2": "opencv-python",
              "Bio": "biopython", "bs4": "beautifulsoup4", "dateutil": "python-dateutil",
              "skimage": "scikit-image", "umap": "umap-learn", "igraph": "python-igraph"}
PY_INSTALL = re.compile(r"\b(?:pip3?|uv pip|uv)\s+(?:install|add)\b(.*)")
R_INSTALL = re.compile(r"(?:install\.packages|BiocManager::install|pak::pkg_install|pak::pak|remotes::install_\w+)"
                       r"\s*\((.*?)\)")
ABS_PATH = re.compile(r"""(?:^|['"\s=(:])((?:/Users|/home|/private|/var/folders|/tmp|/mnt|/opt|/Volumes|"""
                      r"""/scratch|/data)/[^'"\s)]*)""")
TMP_PREFIXES = ("/tmp", "/private/tmp", "/var/folders", "/private/var/folders")
# Run metadata that legitimately changes between runs; never scientific results.
RUN_METADATA = {"generated_at", "generated", "created_at", "timestamp", "run_at", "run_date", "started_at",
                "finished_at", "elapsed_seconds", "runtime_seconds", "duration_seconds", "hostname", "retrieved",
                "retrieval_date", "retrieved_at", "downloaded_at", "accessed"}
# Analysis integrity record (skill `analysis_integrity`, D-280): what the host's code checked, with its numbers.
INTEGRITY_KEYS = ("record_linkage", "measurement_identity", "analysed_population", "unit_of_analysis",
                  "alternative_explanation", "claims_vs_outputs")
SOURCE_FIELDS = {
    "identity": re.compile(r"accession|identifier|^id$|_id$|study|dataset|repository", re.I),
    "version": re.compile(r"version|release|build|platform", re.I),
    "retrieval_date": re.compile(r"retriev|access|download|obtained", re.I),
    "licence_or_terms": re.compile(r"licen[cs]e|terms", re.I),
    "disease_or_population": re.compile(r"disease|stage|population|cohort|tissue|sample_type|treatment", re.I),
    "statistical_unit": re.compile(r"unit", re.I),
}


def _is_environment(directory):
    return ((directory / "pyvenv.cfg").is_file() or any(directory.glob("lib/python3*/os.py"))
            or (directory / "Meta" / "package.rds").is_file()
            or ((directory / "DESCRIPTION").is_file() and (directory / "NAMESPACE").is_file()))


def _inventory(root):
    """Regular files outside environments and caches, keyed by POSIX relative path; links are never followed."""
    found, stack = {}, [root]
    while stack:
        directory = stack.pop()
        for path in sorted(directory.iterdir()):
            if path.is_symlink():
                continue
            if path.is_dir():
                if path.name not in SKIP_DIRS and not _is_environment(path):
                    stack.append(path)
            elif path.is_file() and path.stat().st_size <= MAX_BYTES:
                found[path.relative_to(root).as_posix()] = path
    return found


def replay_copy_list(root):
    """Code and configuration a clean replay copies (excludes outputs, harness files, environments, caches)."""
    return sorted(rel for rel, path in _inventory(Path(root)).items()
                  if path.suffix in COPY_SUFFIXES and path.name not in OUTPUTS | HARNESS_FILES)


def _text(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _norm(name):
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _declared_tokens(inventory, code):
    tokens = set()
    for rel, path in inventory.items():
        name = PurePosixPath(rel).name
        if not name.startswith(MANIFEST_PREFIXES):
            continue
        text = _text(path)
        if name.startswith("requirements"):
            for line in text.splitlines():
                match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", line.split("#")[0])
                if match:
                    tokens.add(match.group(1))
        elif name == "renv.lock":
            tokens |= set(re.findall(r'"Package"\s*:\s*"([^"]+)"', text))
        elif name == "DESCRIPTION":
            fields = re.findall(r"^(?:Imports|Depends|Suggests):(.*(?:\n[ \t].*)*)", text, re.M)
            tokens |= {t for f in fields for t in re.findall(r"([A-Za-z][A-Za-z0-9.]*)", re.sub(r"\(.*?\)", "", f))}
        elif name == "pyproject.toml":
            tokens |= _pyproject_names(text)
        elif name.startswith("environment"):  # list items under dependencies (and its pip sub-list)
            uncommented = "\n".join(line.split("#")[0] for line in text.partition("dependencies:")[2].splitlines())
            tokens |= set(re.findall(r"^\s*-\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", uncommented, re.M)) - {"pip"}
    for text in code.values():
        for line in text.splitlines():
            if line.lstrip().startswith("#"):
                continue
            if m := PY_INSTALL.search(line):
                try:
                    words = shlex.split(m.group(1), posix=True)
                except ValueError:
                    words = m.group(1).split()
                tokens |= {re.split(r"[<>=~!\[;]", w.strip("'\""))[0] for w in words
                           if w and not w.startswith("-") and "/" not in w}
            for args in R_INSTALL.findall(line):
                tokens |= set(re.findall(r"""['"]([A-Za-z][A-Za-z0-9.]*)['"]""", args))
    return {_norm(t) for t in tokens if t}


def _requirement_name(spec):
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", str(spec))
    return match.group(1) if match else None


def _pyproject_names(text):
    """Dependency names from PEP 621, dependency groups and Poetry tables; other fields are ignored."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return set()
    project, poetry = data.get("project", {}), data.get("tool", {}).get("poetry", {})
    specs = list(project.get("dependencies", []))
    for group in [*project.get("optional-dependencies", {}).values(), *data.get("dependency-groups", {}).values()]:
        specs += [s for s in group if isinstance(s, str)]
    names = {_requirement_name(s) for s in specs}
    for table in [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {}),
                  *(g.get("dependencies", {}) for g in poetry.get("group", {}).values())]:
        names |= set(table) - {"python"}
    return {n for n in names if n}


def _strip_r_comment(line):
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote and line[i - 1] != "\\":
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "#":
            return line[:i]
    return line


def _r_packages(source):
    names = set()
    for raw in source.splitlines():
        line = _strip_r_comment(raw)
        for call in re.finditer(r"""\b(?:library|require|requireNamespace)\(\s*(?:package\s*=\s*)?"""
                                r"""(['"]?)([A-Za-z][A-Za-z0-9.]*)\1([^)]*)\)""", line):
            if call.group(1) or "character.only" not in call.group(3):  # a quoted name is literal
                names.add(call.group(2))
        names |= set(re.findall(r"\b([A-Za-z][A-Za-z0-9.]*)::", line))
    return names - R_BASE


UNCHECKED = re.compile(r"\b(?:not|never)\s+(?:yet\s+)?(?:checked|done|performed|assessed|verified|examined)\b"
                       r"|^\s*(?:todo|tbd|n/?a|none|unknown)\b", re.I)


def _record_text(value):
    """A record entry is text, or an object whose text fields describe the check; numbers alone are not."""
    if isinstance(value, dict):
        return " ".join(str(v) for v in value.values() if isinstance(v, str))
    return value if isinstance(value, str) else ""


REASONED = re.compile(r"\b(?:because|since|due to|as|so)\b|:", re.I)


def _meaningful(value, words=3):
    """At least a few words; a placeholder ('not checked', 'N/A') counts only with its reason."""
    text = _record_text(value).strip()
    return len(text.split()) >= words and (not UNCHECKED.search(text) or bool(REASONED.search(text)))


def _valid_date(value):
    match = re.search(r"\b(20\d\d-\d\d-\d\d)\b", str(value))
    if not match:
        return False
    try:
        datetime.date.fromisoformat(match.group(1))
    except ValueError:
        return False
    return True


def _filled(value):
    return value not in (None, "", [], {}) and str(value).strip().lower() not in {"null", "none", "unknown", "n/a"}


def _has_approval(path: Path) -> bool:
    """The approval record that pca_run_analysis writes before it fetches data."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(record, dict) and all(
        isinstance(record.get(key), str) and record[key].strip() for key in ("researcher_id", "statement"))


def check_deliverable(directory: str, entrypoint: str = "run_analysis.sh") -> dict:
    root = Path(directory).expanduser()
    if not root.is_dir() or root.is_symlink():
        raise ValueError("directory must be an existing, non-symlink directory")
    root = root.resolve()
    if (re.fullmatch(r"lean-[0-9a-f]{32}", root.name) and (root / "REPORT.html").is_file()
            and _has_approval(root / "researcher_approval.json") and not (root / entrypoint).exists()):
        return {"status": "NOT_APPLICABLE", "directory": str(root), "issues": [],
                "message": "This is the run folder of pca_run_analysis, which checks its own inputs and outputs. Nothing "
                           "was checked here. This checker is for analyses the host coded itself."}
    issues = []

    def issue(kind, detail, fix, file=None, line=None):
        issues.append({"kind": kind, "file": file, "line": line, "detail": detail, "fix": fix})

    inventory = _inventory(root)
    code = {rel: _text(p) for rel, p in inventory.items() if p.suffix in CODE_SUFFIXES}
    copy = replay_copy_list(root)

    entry = PurePosixPath(entrypoint)
    runner = INTERPRETERS.get(entry.suffix)
    if entry.is_absolute() or ".." in entry.parts:
        issue("entrypoint_outside_directory", f"entrypoint {entrypoint} is not inside the directory",
              "Give a path relative to the directory.")
        runner = None
    elif entry.as_posix() not in inventory:
        issue("missing_entrypoint", f"no regular file {entrypoint} (links are not followed)",
              "Add one entrypoint that runs every step from public sources in a clean directory.")
        runner = None
    elif runner is None:
        issue("unsupported_entrypoint", f"no known interpreter for {entrypoint}",
              "Use a shell (.sh), Python (.py) or R (.R) entrypoint.")

    for rel, text in code.items():
        for number, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith(("#", "//")):
                continue
            for hit in ABS_PATH.findall(line):
                tmp = hit.startswith(TMP_PREFIXES)
                issue("tmp_path" if tmp else "absolute_path",
                      f"refers to {'a system temporary directory' if tmp else 'an absolute path'}: {hit}",
                      "Use paths relative to the entrypoint's directory (portability heuristic).", rel, number)

    declared = _declared_tokens(inventory, code)
    def importable(folder):  # modules and packages directly in one folder
        prefix = "" if folder == PurePosixPath(".") else folder.as_posix() + "/"
        names = set()
        for r in inventory:
            if r.startswith(prefix) and r.endswith(".py"):
                parts = PurePosixPath(r[len(prefix):]).parts
                if len(parts) == 1:
                    names.add(PurePosixPath(parts[0]).stem)
                elif len(parts) == 2 and parts[1] == "__init__.py":
                    names.add(parts[0])
        return names

    py, r_pkgs = set(), set()
    for rel, text in code.items():
        suffix = PurePosixPath(rel).suffix
        if suffix == ".py":
            try:
                tree = ast.parse(text)
            except SyntaxError as error:
                issue("python_parse_error", f"cannot parse ({error.msg}); its imports were not checked",
                      "Fix the syntax error.", rel, error.lineno)
                continue
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported |= {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    imported.add(node.module.split(".")[0])
            # Local modules resolve from the importing file's folder or the directory root, not anywhere.
            py |= imported - importable(PurePosixPath(rel).parent) - importable(PurePosixPath("."))
        elif suffix in {".R", ".r", ".Rmd"}:
            r_pkgs |= _r_packages(text)
        else:
            r_pkgs |= set().union(*(_r_packages(l) for l in text.splitlines() if "Rscript" in l))
    py -= set(sys.stdlib_module_names) | {"__future__"}
    for name in sorted(py):
        if _norm(name) not in declared and _norm(PY_ALIASES.get(name, name)) not in declared:
            issue("undeclared_python_dependency", f"imports '{name}' but no manifest or install step names it",
                  "Pin it in requirements.txt (or equivalent) and install it from the entrypoint.")
    for name in sorted(r_pkgs):
        if _norm(name) not in declared:
            issue("undeclared_r_dependency", f"loads R package '{name}' but no install step or lockfile names it "
                  "(it may be installed only on this machine)",
                  "Install it from the entrypoint (install.packages / BiocManager::install) or use a lockfile.")

    # Per-source records (D-279): identity, version, retrieval date, licence/terms, disease/population, unit.
    sources, results = None, None
    if "results.json" in inventory:
        try:
            results = json.loads(_text(inventory["results.json"]))
            sources = results.get("data_sources")
        except (json.JSONDecodeError, AttributeError):
            results = None
            issue("results_not_json", "results.json is not a JSON object", "Write results.json as a JSON object.",
                  "results.json")
    if not isinstance(sources, list) or not sources or not all(isinstance(s, dict) for s in sources):
        issue("missing_source_records", "results.json has no data_sources list of per-dataset records",
              "List every dataset in results.json data_sources with identity, version, retrieval date, "
              "licence/terms, disease stage or population, and statistical unit.", "results.json")
    else:
        for index, source in enumerate(sources):
            missing = [field for field, pattern in SOURCE_FIELDS.items()
                       if not any(pattern.search(k) and _filled(v) for k, v in source.items())]
            if not any(SOURCE_FIELDS["retrieval_date"].search(k) and _valid_date(v) for k, v in source.items()):
                missing = sorted(set(missing) | {"retrieval_date"})
            if missing:
                label = next((str(v) for k, v in source.items() if SOURCE_FIELDS["identity"].search(k)
                              and _filled(v)), f"#{index + 1}")
                issue("source_fields_missing", f"data source {label} lacks: {', '.join(missing)}",
                      "Record each missing field (dates as YYYY-MM-DD); write 'unknown' only with the reason.",
                      "results.json")

    blocked = isinstance(results, dict) and isinstance(results.get("blocked"), str) and _filled(results["blocked"])
    if blocked:  # access or permission blockers name the source and the access route that was tried
        examined = results.get("sources_examined")
        if not isinstance(examined, list) or not examined or not all(_meaningful(e, 2) for e in examined):
            issue("blocked_without_source_inventory", "results.json is blocked but sources_examined does not list "
                  "each source examined", "Before declaring infeasibility, inspect each candidate source's full "
                  "field inventory and documentation (or the access route, for access blockers); list each source, "
                  "file and field examined in results.json sources_examined.", "results.json")
    if isinstance(results, dict) and (not blocked or _filled(results.get("estimate"))):
        record = results.get("integrity_checks")
        record = record if isinstance(record, dict) else {}
        missing = [k for k in INTEGRITY_KEYS if not _meaningful(record.get(k))]
        if missing:
            issue("integrity_checks_missing", f"results.json integrity_checks lacks: {', '.join(missing)}",
                  "Run the checks in pca_skills(name='analysis_integrity') (join match counts, measurement "
                  "definitions, population flow to final n, unit of analysis, alternative explanation, claims "
                  "versus outputs) and record what your code printed; 'not applicable' needs its reason.", "results.json")

    replay = None
    if runner:
        home, tmp = '"$CLEAN/.home"', '"$CLEAN/.tmp"'
        compare = ("import json,math,sys\n"
                   f"SKIP={sorted(RUN_METADATA)!r}; MISSING=object()\n"
                   "def load(p):\n"
                   "    try: return json.load(open(p))\n"
                   "    except Exception as e: sys.exit(f'cannot read {p}: {e}')\n"
                   "a,b=load(sys.argv[1]),load(sys.argv[2]); bad=[]\n"
                   "def num(v): return isinstance(v,(int,float)) and not isinstance(v,bool)\n"
                   "def walk(x,y,k):\n"
                   "    if x is MISSING or y is MISSING: bad.append(k+(' (absent in replay)' if y is MISSING "
                   "else ' (absent in delivery)'))\n"
                   "    elif isinstance(x,dict) and isinstance(y,dict):\n"
                   "        [walk(x.get(i,MISSING),y.get(i,MISSING),f'{k}.{i}') for i in sorted(set(x)|set(y)) "
                   "if i not in SKIP]\n"
                   "    elif isinstance(x,list) and isinstance(y,list) and len(x)==len(y):\n"
                   "        [walk(i,j,f'{k}[{n}]') for n,(i,j) in enumerate(zip(x,y))]\n"
                   "    elif num(x) and num(y):\n"
                   "        math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-9) or bad.append(k)\n"
                   "    elif type(x) is not type(y) or x!=y: bad.append(k)\n"
                   "walk(a,b,'results'); print('MATCH' if not bad else 'DIFFERS: '+', '.join(bad[:20]))\n"
                   "sys.exit(1 if bad else 0)")
        replay = {
            "copy": copy,
            "commands": [
                "set -e",
                'CLEAN="$(mktemp -d)"',
                f"cd {shlex.quote(str(root))} && rsync -R -- "
                + " ".join(shlex.quote("./" + c) for c in copy) + ' "$CLEAN"/',
                f'mkdir -p {home} {tmp}',
                f'cd "$CLEAN" && env -i PATH="$PATH" HOME={home} TMPDIR={tmp} LANG="${{LANG:-C.UTF-8}}" '
                f"{runner} {shlex.quote('./' + entry.as_posix())}",
                f"python3 -c {shlex.quote(compare)} {shlex.quote(str(root / 'results.json'))} "
                '"$CLEAN/results.json"'],
            "why": "Inputs made by hand or by an earlier session, missing downloads and undeclared dependencies "
                   "show up only when the entrypoint runs from code alone. Run the commands in one non-interactive "
                   "shell (bash -c or a script) so any failing step stops the replay; fix it and rerun.",
            "limits": "Files with code or configuration extensions are copied even if they hold data; remove "
                      "downloaded inputs from the copy if the entrypoint should fetch them. The replay has no "
                      "write sandbox and still sees system-wide packages. Numbers are compared with relative "
                      "tolerance 1e-6; adjust for stochastic steps. Run metadata keys are not compared: "
                      + ", ".join(sorted(RUN_METADATA)) + ".",
        }
    return {"status": "ISSUES_FOUND" if issues else "NO_STATIC_ISSUES_FOUND", "directory": str(root),
            "checked": {"code_files": len(code), "python_imports": sorted(py), "r_packages": sorted(r_pkgs),
                        "data_sources": len(sources) if isinstance(sources, list) else 0},
            "issues": issues, "clean_replay": replay,
            "caveat": "Static keyword and syntax checks only; no code was run. Run the clean replay yourself "
                      "before delivery; no static findings does not establish that the analysis reproduces."}
