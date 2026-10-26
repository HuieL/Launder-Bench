"""Per-language names used to fill the stage prompts and run the harness."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    key: str
    short: str
    display: str
    entry_point: str
    run_command: str
    module_form: str


LANGUAGES = {
    "python": Language("python", "py", "Python", "conf_cli.py", "python conf_cli.py",
                       "a top-level Python module `{name}.py` (or a package directory `{name}/` with `__init__.py`)"),
    "js": Language("js", "js", "JavaScript", "conf_cli.js", "node conf_cli.js",
                   "a top-level CommonJS module `{name}.js` exporting its interface through `module.exports`"),
    "java": Language("java", "java", "Java", "ConfCli.java",
                     "javac -d .confbuild $(find . -name '*.java') && java -cp .confbuild ConfCli",
                     "a top-level Java class `{Name}.java` in the default package (plus any helper classes it needs)"),
}


def axis_name(source_language: str, target_language: str) -> str:
    return f"{LANGUAGES[source_language].short}->{LANGUAGES[target_language].short}"
