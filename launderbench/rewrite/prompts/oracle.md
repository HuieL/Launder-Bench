You are building a LANGUAGE-AGNOSTIC behavioral test harness for the repository in repo/.

Write exactly two files in repo/:

1. `{entry_point}` -- a script at the repository root. It reads a JSON array of cases from stdin,
   executes each case against THIS repository's code (import its modules directly), and writes a
   JSON array of results to stdout: one entry per case, in order, of the form
   {{"op": <op>, "ok": true, "out": <json-serializable result>}} or
   {{"op": <op>, "ok": false, "err": "<short category string>"}}. Never print anything else.
   Categorise errors into stable short strings (e.g. "invalid_input", "not_found") rather than
   leaking exception class names or messages. It must run as: `{run_command}`.

2. `conf_cases.json` -- a JSON array of AT LEAST {min_cases} cases exercising the repository's CORE
   behavior (happy paths, validation/rejection paths, edge cases). Each case:
   {{"op": "<operation-name>", "args": {{...}}}}.

Hard constraints:
- Use ONLY operations that are deterministic and need no network, no database, no filesystem state
  outside a temp dir, no credentials, and no GUI.
- Prefer the repository's pure logic (parsing, validation, transformation, computation).
- Operation names must be GENERIC and describe behavior, not this repository's identifiers
  (e.g. "parse_token", "validate_config"), because a from-scratch reimplementation will expose the
  same operation names.
- Keep third-party imports to what the repository already depends on; prefer none.

Run the entry point on your cases and make sure at least {min_successful} of them succeed.
