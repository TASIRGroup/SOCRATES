"""Layer boundaries: the model and core layers import neither the web service nor the evaluation, and the internal import graph resolves without cycles."""

import ast
from importlib.util import resolve_name
from pathlib import Path


def dependencies():
    root = Path(__file__).resolve().parents[1]
    graph = {}
    for path in (root/'socrates').rglob('*.py'):
        parts = path.relative_to(root).with_suffix('').parts
        module = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        package = module if parts[-1] == '__init__' else module.rsplit('.', 1)[0]
        graph[module] = set()
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom):
                target = resolve_name('.'*node.level+(node.module or ''), package) if node.level else node.module
                if target and target.startswith('socrates.'):
                    graph[module].add(target)
            elif isinstance(node, ast.Import):
                graph[module].update(a.name for a in node.names if a.name.startswith('socrates.'))
    return graph


def test_models_and_core_do_not_depend_on_web_or_evaluation():
    graph = dependencies()
    for module, targets in graph.items():
        if module.startswith('socrates.core.'):
            assert all(t.startswith('socrates.core.') for t in targets), (module, targets)
        if module.startswith('socrates.modules.'):
            assert all(t.startswith(('socrates.core.', 'socrates.modules.')) for t in targets), (module, targets)
        if module.startswith('socrates.runtime.'):
            assert all(t.startswith(('socrates.core.', 'socrates.modules.', 'socrates.runtime.')) for t in targets), (module, targets)


def test_internal_imports_exist_and_have_no_cycles():
    graph = dependencies()
    visited, active = set(), set()

    def visit(module):
        assert module not in active, f'Circular dependency at {module}'
        if module in visited:
            return
        active.add(module)
        for target in graph[module]:
            assert target in graph, f'{module} imports missing module {target}'
            visit(target)
        active.remove(module)
        visited.add(module)

    for module in graph:
        visit(module)
