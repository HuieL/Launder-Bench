"""Contract vocabulary split and surviving source-chosen tokens.

A contract literal is *external* when at least one measured same-domain
reference repository also contains it (the outside world fixes it); otherwise
it is *self-chosen* by the source. The external-vocabulary recipe passes only
external literals to the unit rewriters, and the critic receives the
source-chosen tokens that survive in the composed repository.
"""
from __future__ import annotations

import re

from ..repo_io import code_tokens

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_UNIVERSAL = frozenset("""true false null none nan inf str int float bool list dict set type object class
def return self this new var let const function import from export error err exception raise throw try
catch finally if else elif for while in is not and or json yaml text data value key name id url path file
line code test main run get set add remove update delete create read write open close start stop""".split())
MIN_LENGTH = 4


def _distinctive(token: str) -> bool:
    return len(token) >= MIN_LENGTH and token not in _UNIVERSAL and token[0].isalpha()


def reference_vocabulary(reference_files: list[dict[str, str]]) -> set[str]:
    vocab: set[str] = set()
    for files in reference_files:
        vocab.update(code_tokens("\n".join(files.values())))
    return vocab


def is_external(literal: str, references: set[str]) -> bool:
    """A literal is external when every distinctive word in it occurs in some reference."""
    words = [w.lower() for w in _WORD.findall(literal)]
    return all(not _distinctive(w) or w in references for w in words)


def source_chosen_tokens(source_files: dict[str, str], references: set[str]) -> set[str]:
    """Distinctive source tokens that no same-domain reference contains."""
    return {t for t in code_tokens("\n".join(source_files.values())) if _distinctive(t) and t not in references}


def surviving_tokens(artifact_files: dict[str, str], chosen: set[str]) -> list[str]:
    present = set(code_tokens("\n".join(artifact_files.values())))
    return sorted(chosen & present, key=lambda t: (-len(t), t))
