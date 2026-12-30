"""The common step format. An adapter for another agent only has to produce these."""
from dataclasses import asdict, dataclass

# kinds: run (program), test, edit, view, search, submit, other, invalid (no usable command)


@dataclass(slots=True)
class Step:
    index: int
    kind: str
    command: str  # normalised full command, including edit bodies
    file: str = ""  # file being edited or viewed, when known
    error: str = ""  # normalised error signature; empty means no error seen
    n_failed: int = -1  # failing tests, -1 when no test summary was printed
    n_passed: int = -1
    output_id: str = ""  # hash of normalised output

    def to_dict(self) -> dict:
        return asdict(self)
