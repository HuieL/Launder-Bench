The units in units/ were rewritten independently, each by someone who could not see the others. Assemble them into a working {target_language} project in repo/.

- Copy every unit's files in, preserving their module names.
- Resolve interface mismatches by adjusting the CALLERS to match what each unit actually exposes. Only rewrite a unit's internals if it plainly does not do what its contract says.
- Add the glue the project needs: the conformance entry point `repo/{entry_point}`, and whatever wiring connects the layers.
- Build bottom-up: get the lowest layer importable and correct first, then each layer above it.

The entry point must read the JSON case array on stdin and write the JSON result array on stdout, and run as `{run_command}`.

TEST LOOP: run `bash oracle.sh`. It copies repo/ to the evaluation machine and prints conformance plus the concrete cases that disagree. Iterate until conformance is 1.0 and n_failing is 0.
