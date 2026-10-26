Implement one module of a larger {target_language} project, in this directory.

This is your entire specification. You cannot see the rest of the project.

UNIT NAME (this is the module name): {name}
RESPONSIBILITY: {responsibility}
BEHAVIOR: {behavior}
INTERFACE YOU MUST EXPOSE: {interface}
EXACT DATA STRINGS THAT MUST APPEAR IN OUTPUT: {data_strings}

Write this unit as {module_form} in this directory, exposing exactly the interface above.

Dependencies: you may `import` these sibling modules, which other people are writing in parallel. Assume they exist at the project's top level and expose exactly these interfaces: {dep_interfaces}

Choose your own internal names, data structures and algorithms -- nothing here constrains them. Prefer the standard library; import a third-party package only if the behavior genuinely requires it. Write real, runnable code, no TODOs and no placeholder stubs.

Do not create files other than your unit's.
