"""Adapter: SWE-agent text logs -> Steps. Text is only read, never executed."""
import hashlib
import re

from .schema import Step

VIEW = {"open", "goto", "scroll_up", "scroll_down", "cat", "head", "tail", "less", "more", "ls",
        "pwd", "cd", "tree", "nl", "wc", "sed", "awk", "echo", "diff"}
SEARCH = {"search_dir", "search_file", "find_file", "grep", "find", "rg", "ack", "ag"}
RUNNERS = {"python", "python3", "python2", "bash", "sh", "make", "node", "npm", "poetry", "pipenv",
           "coverage", "ipython", "cargo", "go", "java"}

_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)
_PROMPT = re.compile(r"\n?\(Open file: (.*?)\)\n\(Current directory: (.*?)\)\nbash-\$\s*$", re.S)
_TEST = re.compile(r"(^|[\s/])(pytest|py\.test|tox|nosetests|unittest)\b|manage\.py test|"
                   r"runtests\.py|setup\.py test")
_EXC = re.compile(r"^(?:E\s+)?((?:[A-Za-z_][\w]*\.)*[A-Za-z_]\w*"
                  r"(?:Error|Exception|Exit|Interrupt|Warning|Failure|Failed|NotFound|DoesNotExist|"
                  r"Timeout|Invalid\w*))(?::\s*(.*))?$")
_SHELL = re.compile(r"(command not found|No such file or directory|Permission denied|"
                    r"[Ss]yntax error near|syntax error: unexpected|unexpected EOF while looking|"
                    r"can't open file|cannot access|No module named|unrecognized arguments|"
                    r"Is a directory|not a git repository|fatal: )")
_TOOL_ERR = re.compile(r"^(Error: .*|(?:File|Directory) .* not found.*|No file open.*)$", re.M)
_USAGE = re.compile(r"^(Usage: .*)$", re.M)
# errors a program prints itself, without a traceback
_PRINTED = re.compile(r"^(?:\S+: )?(?:\x1b\[[\d;]*m)*(?:\[?(?:ERROR|Error|FATAL|fatal)\]?\s*:|"
                      r"error: |\[ERROR\]|(?:An |The )?(?:unexpected )?[Ee]rror (?:occurred|was|raised|"
                      r"while)\b|Error \w+ing\b|Exception occurred|Test failed\b|(?:Caught|Unexpected) (?:an )?(?:error|exception))|^\S+ \S+ .{0,20}\[ERROR\]")
_COUNT = {k: re.compile(rf"\b(\d+) {k}\b") for k in ("failed", "passed", "error", "errors")}
_SUMMARY = re.compile(r"^=*\s*((?:\d+ \w+(?:, )?)+) in [\d.:]+ ?s?.*$|^(?:no tests ran in .*)$", re.M)
_UNIT_FAIL = re.compile(r"^FAILED \((.*?)\)\s*$", re.M)
_UNIT_RAN = re.compile(r"^Ran (\d+) tests? in", re.M)
_FAILED_ID = re.compile(r"^(?:FAILED|ERROR):? (\S+)", re.M)


def normalise(text: str) -> str:
    """Drop details that change between identical errors: addresses, times, line numbers."""
    text = re.sub(r"0x[0-9a-fA-F]+", "0xX", text)
    text = re.sub(r"/tmp/[\w./-]+", "/tmp/X", text)
    text = re.sub(r"\bline \d+", "line N", text)
    text = re.sub(r"\b\d+\.\d+ ?s(?:econds)?\b", "Ts", text)
    text = re.sub(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d[.,\d]*", "TIME", text)
    return re.sub(r"\s+", " ", text).strip()


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:12]


def _tool_error(text: str) -> str:
    m = _TOOL_ERR.search(text) or _USAGE.search(text)
    return normalise(m.group(1))[:300] if m else ""


def extract_command(message: str) -> str:
    blocks = _BLOCK.findall(message or "")
    return blocks[-1].strip() if blocks else ""


def _segments(line: str) -> list[list[str]]:
    out = []
    for part in re.split(r"&&|\|\||;|\|", line):
        words = part.split()
        while words and re.match(r"^\w+=\S*$", words[0]):  # FOO=bar python ...
            words = words[1:]
        if words:
            out.append(words)
    return out


def classify(command: str) -> str:
    if not command:
        return "invalid"
    line = command.split("\n", 1)[0].strip()
    segs = _segments(line)
    if not segs:
        return "invalid"
    heads = [s[0].rsplit("/", 1)[-1] for s in segs]
    if heads[0] == "submit":
        return "submit"
    if heads[0] in ("edit", "create"):
        return "edit"
    active = [(h, s) for h, s in zip(heads, segs) if h not in ("cd", "export", "source")]
    if not active:
        return "view"
    head, words = active[0]
    if head in SEARCH:
        return "search"
    if head in VIEW:
        return "edit" if head == "sed" and "-i" in words else "view"
    if _TEST.search(line):
        return "test"
    if head in RUNNERS or words[0].startswith("./") or re.match(r"python\d", head):
        return "run"
    return "other"


def _test_counts(body: str) -> tuple[int, int]:
    m = None
    for m in _SUMMARY.finditer(body):
        pass
    if m:
        s = m.group(0)

        def get(k):
            hit = _COUNT[k].search(s)
            return int(hit.group(1)) if hit else 0
        return get("failed") + max(get("error"), get("errors")), get("passed")
    ran = _UNIT_RAN.search(body)
    if ran:
        total = int(ran.group(1))
        bad = _UNIT_FAIL.search(body)
        n_bad = sum(int(x) for x in re.findall(r"(?:failures|errors)=(\d+)", bad.group(1))) if bad else 0
        return n_bad, max(total - n_bad, 0)
    return -1, -1


def error_signature(kind: str, body: str, n_failed: int) -> str:
    """Return a normalised error, or '' if the step did not fail.

    Source code shown by view, search and edit commands often contains words such as
    ValueError, so those kinds are only checked for the tool's own error messages.
    """
    head = body[:600]
    if "EXECUTION TIMED OUT" in body:
        return "timeout"
    if "EXECUTION FAILED OR COMMAND MALFORMED" in head:
        return "command malformed"
    if kind == "invalid":
        return "invalid command"
    if kind == "edit":
        if "Your proposed edit has introduced new syntax error" in head:
            block = body.split("ERRORS:", 1)[-1].split("This is how your edit", 1)[0]
            return normalise("edit rejected: " + " | ".join(
                sorted({x.strip("- ").strip() for x in block.splitlines() if x.strip()})))[:300]
        return _tool_error(head)
    if kind in ("view", "search"):
        first = "\n".join(body.lstrip().split("\n")[:2])
        if found := _tool_error(first):
            return found
        first = first.split("\n")[0]
        # shell errors look like "ls: cannot access ..."; file listings and matches do not
        if re.match(r"^(?:/bin/)?[\w.-]+: ", first) and _SHELL.search(first):
            return normalise(first)[:300]
        return ""
    if kind == "submit":
        return ""
    lines = body.rstrip().splitlines()
    if n_failed > 0:
        ids = sorted(set(_FAILED_ID.findall(body)))[:20]
        why = [m.group(0) for m in map(_EXC.match, lines) if m][:1]
        return normalise("tests failed: " + " ".join(ids) + " :: " + " ".join(why))[:300]
    if n_failed == 0:
        return ""
    if "Traceback (most recent call last)" in body or "SyntaxError" in body:
        tail = body[body.rfind("Traceback (most recent call last)"):] if "Traceback" in body else body
        for line in tail.splitlines()[1:]:
            m = _EXC.match(line.strip()) if line[:1] not in (" ", "\t") else None
            if m and not m.group(1).endswith("Warning"):
                return normalise(m.group(0))[:300]
        # exceptions with unusual names: first unindented line after the frames
        rest = [x for x in tail.splitlines()[1:] if x and x[0] not in " \t"]
        if rest:
            return normalise(rest[0])[:300]
        return "traceback"
    for line in lines[:3] + lines[-3:]:
        if _SHELL.search(line):
            return normalise(line)[:300]
    for line in lines:
        m = _EXC.match(line)
        if _PRINTED.match(line) or (m and not m.group(1).endswith("Warning")):
            return normalise(line)[:300]
    return ""


def parse_session(messages: list[dict]) -> list[Step]:
    steps: list[Step] = []
    open_file = ""
    for i, msg in enumerate(messages):
        if msg["role"] != "ai":
            continue
        has_reply = i + 1 < len(messages) and messages[i + 1]["role"] == "user"
        raw = (messages[i + 1]["text"] or "") if has_reply else ""
        command = extract_command(msg["text"])
        kind = classify(command)
        prompt = _PROMPT.search(raw)
        body = raw[: prompt.start()] if prompt else raw
        target = open_file  # `edit` acts on the file that was open before the command
        if prompt:
            open_file = "" if prompt.group(1) == "n/a" else prompt.group(1)
        if kind == "view" or command.startswith("create"):
            target = open_file
        n_failed, n_passed = _test_counts(body) if kind in ("test", "run", "other") else (-1, -1)
        steps.append(Step(
            index=len(steps) + 1, kind=kind, command=" ".join(command.split())[:2000],
            file=target if kind in ("edit", "view") else "",
            error=error_signature(kind, body, n_failed) if has_reply else "",
            n_failed=n_failed, n_passed=n_passed, output_id=_hash(normalise(body))))
    return steps
