repo/ still contains identifiers or strings that belong to ANOTHER project -- the one whose behavior this project reproduces. They are that project's own naming choices, not anything the behavior requires, and they must not appear in independently written code.

The surviving tokens are listed in leaks.json. Remove every one of them: rename identifiers to your own unrelated terms everywhere they occur, and reword any comment, message or documentation string containing them. Do NOT change observable behavior, and do NOT touch values the specification marks as externally required (protocol fields, third-party API keys, file-format field names). If one of these tokens appears in a value the conformance cases compare against, KEEP it -- behavior wins.

TEST LOOP: run `bash oracle.sh` after each substantial change. Conformance must stay 1.0.
