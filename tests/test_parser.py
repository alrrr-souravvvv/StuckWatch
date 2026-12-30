import pytest

from stuckwatch.swe_agent import classify, normalise, parse_session

TAIL = "\n(Open file: /r/a.py)\n(Current directory: /r)\nbash-$"


def step(cmd, out):
    msgs = [{"role": "system", "text": None}, {"role": "user", "text": "ISSUE"},
            {"role": "ai", "text": f"Thinking.\n\n```\n{cmd}\n```"},
            {"role": "user", "text": out + TAIL}]
    return parse_session(msgs)[0]


@pytest.mark.parametrize("cmd,kind", [
    ("edit 1:2\nx\nend_of_edit", "edit"), ("create a.py", "edit"), ("open a.py 3", "view"),
    ("cd x && pytest -q", "test"), ("python -m unittest a", "test"), ("python a.py", "run"),
    ("PYTHONPATH=. python a.py", "run"), ("./x.sh", "run"), ("grep -r pytest .", "search"),
    ("cat pytest.ini", "view"), ("sed -i s/a/b/ f", "edit"), ("submit", "submit"),
    ("pip install x", "other"), ("", "invalid")])
def test_classify(cmd, kind):
    assert classify(cmd) == kind


@pytest.mark.parametrize("cmd", ["open a.py", "search_file ValueError", "grep -n Error a.py"])
def test_reading_code_that_mentions_errors_is_not_an_error(cmd):
    src = "12:    raise ValueError('bad')\n13:Traceback (most recent call last)\nError handling: x"
    assert step(cmd, src).error == ""


def test_successful_edit_showing_error_code_is_not_an_error():
    assert step("edit 1:1\nx\nend_of_edit", "[File: a.py]\n1:raise ValueError()\nFile updated.").error == ""


@pytest.mark.parametrize("cmd,out,expect", [
    ("python a.py", "Traceback (most recent call last):\n  File 'a', line 3\n    f()\nTypeError: bad x",
     "TypeError: bad x"),
    ("dvc init", "ERROR: failed to initiate DVC", "ERROR: failed to initiate DVC"),
    ("python a.py", "An error occurred: missing 'port'\ndone", "An error occurred: missing 'port'"),
    ("python a.py", "AssertionError: Expected token", "AssertionError: Expected token"),
    ("find_file x /q", "Directory /q not found", "Directory /q not found"),
    ("search_file a b", "Usage: search_file <t> [<file>]\nError: File name b not found. Try again.",
     "Error: File name b not found. Try again."),
    ("foo", "/bin/bash: line 31: foo: command not found", "/bin/bash: line N: foo: command not found"),
])
def test_errors_found(cmd, out, expect):
    assert step(cmd, out).error == expect


@pytest.mark.parametrize("out", ["Script completed successfully, no errors.", "3 errors fixed",
                                 "x.py:3: DeprecationWarning: old", "Test: no exception"])
def test_clean_output(out):
    assert step("python a.py", out).error == ""


def test_pytest_counts_and_signature():
    out = ("FAILED t.py::test_a - AssertionError: x\n"
           "==== 1 failed, 44 passed, 2 warnings in 0.40s ====")
    s = step("pytest t.py", out)
    assert (s.n_failed, s.n_passed) == (1, 44) and "t.py::test_a" in s.error
    assert step("pytest t.py", "==== 45 passed in 0.4s ====").error == ""


def test_unittest_counts():
    s = step("python -m unittest a", "Ran 5 tests in 0.1s\n\nFAILED (failures=1, errors=1)")
    assert (s.n_failed, s.n_passed) == (2, 3)


def test_identical_errors_match_despite_changing_details():
    a = "obj at 0x7f01 line 3 took 0.21s"
    assert normalise(a) == normalise("obj at 0xbeef line 99 took 4.90s")
    assert normalise("KeyError: 'a'") != normalise("KeyError: 'b'")


def test_rejected_edit():
    out = ("Your proposed edit has introduced new syntax error(s). Read.\n\nERRORS:\n"
           "- E999 IndentationError: unexpected indent\n\nThis is how your edit would have looked")
    assert step("edit 1:1\n x\nend_of_edit", out).error.startswith("edit rejected: E999")
