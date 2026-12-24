"""Check a complete candidate in memory without importing project modules."""

import ast
import json
import symtable


def _relative_imports(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for item in node.names:
                if item.name != "*":
                    yield node.module, item.name


def _check_first_assignment(path, source):
    # In a function, assignment makes the name local even on its right side.
    # Only check the first statement, where no earlier control flow can bind it.
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
        if not body or not isinstance(body[0], ast.Assign):
            continue
        assignment = body[0]
        call = assignment.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        name = call.func.id
        if any(isinstance(arg, ast.arg) and arg.arg == name for arg in ast.walk(fn.args)):
            continue
        if any(isinstance(t, ast.Name) and t.id == name for t in assignment.targets):
            raise ValueError(f"{path.name}:{call.lineno}: local variable {name} shadows the function "
                             "being called. Give the result a different name or return it directly.")


def review_changes(originals, changed, *, check_exports=True):
    """Check syntax, then verify new static re-exports between edited Python files.

    A direct apply with explicit tests uses the live import machinery for the
    second check so dynamic exports still get the existing test/repair path.
    """
    for path, raw in changed.items():
        try:
            if path.suffix == ".py":
                compile(raw.decode(), path.name, "exec", dont_inherit=True)
                _check_first_assignment(path, raw.decode())
            elif path.suffix == ".json":
                json.loads(raw)
        except (SyntaxError, ValueError, OverflowError, RecursionError) as error:
            raise ValueError(f"Fix {path.name} before applying: {error}") from error
    if not check_exports:
        return
    for path, raw in changed.items():
        if path.name != "__init__.py":
            continue
        try:
            existing = set(_relative_imports((originals[path] or b"").decode()))
        except (SyntaxError, RecursionError):
            existing = set()
        for module, name in _relative_imports(raw.decode()):
            target = path.parent.joinpath(*module.split(".")).with_suffix(".py")
            if target not in changed or (module, name) in existing:
                continue
            table = symtable.symtable(changed[target].decode(), target.name, "exec")
            bound = {s.get_name() for s in table.get_symbols()
                     if s.is_assigned() or s.is_imported() or s.is_namespace()}
            if name not in bound and "__getattr__" not in bound:
                raise ValueError(f"{path.name} imports {name} but {target.name} does not define it. "
                                 "Include its implementation and the export in the same patch.")
