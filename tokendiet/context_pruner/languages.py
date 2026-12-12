"""Language registry. Grammars are optional wheels, loaded lazily on first use.

Install with:  pip install -e .[ast]
A missing grammar disables that language only; a missing tree_sitter disables
symbol extraction (smart_diff keeps working).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import PurePath
from typing import Any

EXTRACTOR_VERSION = "1"


class GrammarUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class LangSpec:
    name: str
    package: str                 # pip distribution / module providing the grammar
    func: str                    # function in that module returning the language pointer
    defs: dict[str, str]         # node type -> symbol kind
    containers: frozenset[str]   # def node types whose body holds member symbols
    wrappers: dict[str, str]     # node type -> field holding the wrapped definition ("" = first def child)
    imports: frozenset[str]
    passthrough: frozenset[str] = frozenset()  # body-level nodes to descend through
    comment_types: frozenset[str] = frozenset({"comment"})
    extras: dict[str, Any] = field(default_factory=dict)


_JS_DEFS = {
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "class_declaration": "class",
    "method_definition": "method",
    "lexical_declaration": "function",   # only when a declarator holds a function (checked in extractor)
    "variable_declaration": "function",
}
_TS_DEFS = {
    **_JS_DEFS,
    "abstract_class_declaration": "class",
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "enum_declaration": "enum",
    "method_signature": "method",
    "abstract_method_signature": "method",
    "internal_module": "namespace",
    "function_signature": "function",
}
_JS_COMMON = dict(
    containers=frozenset({"class_declaration", "abstract_class_declaration", "interface_declaration", "internal_module"}),
    wrappers={"export_statement": "declaration"},
    imports=frozenset({"import_statement"}),
)

SPECS: dict[str, LangSpec] = {
    "python": LangSpec(
        "python", "tree_sitter_python", "language",
        defs={"class_definition": "class", "function_definition": "function"},
        containers=frozenset({"class_definition"}),
        wrappers={"decorated_definition": "definition"},
        imports=frozenset({"import_statement", "import_from_statement"}),
    ),
    "javascript": LangSpec("javascript", "tree_sitter_javascript", "language", defs=_JS_DEFS, **_JS_COMMON),
    "typescript": LangSpec("typescript", "tree_sitter_typescript", "language_typescript", defs=_TS_DEFS, **_JS_COMMON),
    "tsx": LangSpec("tsx", "tree_sitter_typescript", "language_tsx", defs=_TS_DEFS, **_JS_COMMON),
    "java": LangSpec(
        "java", "tree_sitter_java", "language",
        defs={
            "class_declaration": "class", "interface_declaration": "interface", "enum_declaration": "enum",
            "record_declaration": "record", "annotation_type_declaration": "annotation",
            "method_declaration": "method", "constructor_declaration": "constructor",
        },
        containers=frozenset({"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}),
        wrappers={},
        imports=frozenset({"import_declaration"}),
        passthrough=frozenset({"enum_body_declarations"}),
        comment_types=frozenset({"block_comment", "line_comment"}),
    ),
    "go": LangSpec(
        "go", "tree_sitter_go", "language",
        defs={"function_declaration": "function", "method_declaration": "method", "type_declaration": "type"},
        containers=frozenset(),
        wrappers={},
        imports=frozenset({"import_declaration"}),
    ),
    "rust": LangSpec(
        "rust", "tree_sitter_rust", "language",
        defs={
            "function_item": "function", "function_signature_item": "function", "struct_item": "struct",
            "enum_item": "enum", "trait_item": "trait", "impl_item": "impl", "mod_item": "module",
            "type_item": "type", "macro_definition": "macro", "union_item": "union",
        },
        containers=frozenset({"impl_item", "trait_item", "mod_item"}),
        wrappers={},
        imports=frozenset({"use_declaration"}),
        comment_types=frozenset({"line_comment", "block_comment"}),
    ),
}

EXTENSIONS: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
}

_versions: dict[str, str] = {}


def language_for(path: str | PurePath) -> str | None:
    return EXTENSIONS.get(PurePath(path).suffix.lower())


def tree_sitter_available() -> bool:
    try:
        importlib.import_module("tree_sitter")
    except ImportError:
        return False
    return True


def new_parser(lang: str) -> Any:
    spec = SPECS[lang]
    try:
        import tree_sitter as ts
    except ImportError as exc:
        raise GrammarUnavailable("tree-sitter is not installed: pip install 'token-diet-mcp[ast]'") from exc
    try:
        grammar = importlib.import_module(spec.package)
    except ImportError as exc:
        dist = spec.package.replace("_", "-")
        raise GrammarUnavailable(f"{lang} grammar not installed: pip install {dist}") from exc
    return ts.Parser(ts.Language(getattr(grammar, spec.func)()))


def parser_version(lang: str) -> str:
    """Cache key component: changes when the extractor or grammar version changes."""
    if lang not in _versions:
        dist = SPECS[lang].package.replace("_", "-")
        try:
            grammar = metadata.version(dist)
        except metadata.PackageNotFoundError:
            grammar = "?"
        try:
            core = metadata.version("tree-sitter")
        except metadata.PackageNotFoundError:
            core = "?"
        _versions[lang] = f"x{EXTRACTOR_VERSION}/ts{core}/{lang}{grammar}"
    return _versions[lang]
