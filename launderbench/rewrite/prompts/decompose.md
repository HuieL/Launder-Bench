Decompose the {source_language} project in {target}/ into its core modules so that each can be
rewritten independently by someone who cannot see the rest of the project.

Write units.json: a JSON array of the core units, ordered BOTTOM-UP so each unit depends only on
units that appear before it. Each entry:

{{"name": "<short lowercase slug, used as the module name>",
 "layer": <int, 1 = depends on nothing internal>,
 "responsibility": "<one sentence>",
 "behavior": "<precise observable behavior: inputs, outputs, error categories, defaults, boundary
               and edge cases, data formats, ordering>",
 "interface": "<exactly what this unit exposes to the units above it: function and class names,
                signatures, and the meaning of every argument and return value>",
 "data_strings": ["<exact literal values this unit's behavior fixes>"],
 "depends_on": ["<names of units this one imports>"]}}

Rules:
- Each unit must be fully implementable from its own entry alone. Its rewriter is told nothing about the rest of the project except the interfaces of the units it depends on.
- `interface` is the contract between units and the only channel of coordination between them.
- Together the units must cover every behavior the conformance cases exercise.
- Use {min_units}-{max_units} units. Fewer for a small project.
- Do NOT record file names, directory layout, or the original project's name anywhere.

Write only units.json.
