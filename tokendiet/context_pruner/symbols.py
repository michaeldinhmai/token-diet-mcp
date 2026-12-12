"""Symbol-table extraction with tree-sitter, cached in ast_cache by path + SHA-256."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tokendiet.context_pruner.languages import SPECS, LangSpec, language_for, new_parser, parser_version
from tokendiet.db import Database
from tokendiet.tokens import TokenCounter

MAX_PARSE_BYTES = 2 * 1024 * 1024
SIGNATURE_CHARS = 240
DOC_CHARS = 160
MAX_MEMBER_DEPTH = 3
_FUNC_VALUES = {"arrow_function", "function_expression", "function", "generator_function", "class", "class_expression"}
_CLASSLIKE = {"class", "interface", "impl", "trait", "record", "enum", "namespace", "module", "struct"}
_WORD = re.compile(r"[A-Za-z_$][\w$]*")

_local = threading.local()


@dataclass(slots=True)
class Symbol:
    kind: str
    name: str
    qualname: str
    signature: str
    doc: str
    start_line: int   # 1-based, includes decorators/export/doc-less wrapper
    end_line: int
    def_line: int     # line of the definition keyword itself
    start_byte: int
    end_byte: int
    depth: int
    parent: str | None = None


@dataclass(slots=True)
class ImportStmt:
    text: str
    start_line: int
    names: list[str]


@dataclass(slots=True)
class FileSymbols:
    path: str
    language: str
    sha256: str
    lines: int
    source_tokens: int
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[ImportStmt] = field(default_factory=list)
    cached: bool = False

    def to_json(self) -> str:
        return json.dumps(
            {"lines": self.lines, "symbols": [asdict(s) for s in self.symbols],
             "imports": [asdict(i) for i in self.imports]},
            separators=(",", ":"),
        )


class UnsupportedFile(ValueError):
    pass


# ---------------------------------------------------------------------------- extraction


def _parser(lang: str):
    cache = getattr(_local, "parsers", None)
    if cache is None:
        cache = _local.parsers = {}
    if lang not in cache:
        cache[lang] = new_parser(lang)  # tree-sitter parsers aren't shared across threads
    return cache[lang]


def _text(src: bytes, node) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class _Extractor:
    def __init__(self, spec: LangSpec, src: bytes):
        self.spec = spec
        self.src = src
        self.symbols: list[Symbol] = []
        self.imports: list[ImportStmt] = []

    # -- walking -----------------------------------------------------------------

    def walk(self, container, parent: Symbol | None, depth: int) -> None:
        for child in container.named_children:
            t = child.type
            if depth == 0 and t in self.spec.imports:
                self.imports.extend(self._imports(child))
                continue
            if t in self.spec.passthrough:
                self.walk(child, parent, depth)
                continue
            if t not in self.spec.defs and t not in self.spec.wrappers:
                continue
            inner = child
            if t in self.spec.wrappers:
                inner = self._unwrap(child)
                if inner is None:
                    continue
            self.handle(inner, child, parent, depth)

    def _unwrap(self, wrapper):
        field_name = self.spec.wrappers[wrapper.type]
        inner = wrapper.child_by_field_name(field_name) if field_name else None
        if inner is None:
            inner = next((c for c in wrapper.named_children if c.type in self.spec.defs), None)
        return inner if inner is not None and inner.type in self.spec.defs else None

    def handle(self, node, outer, parent: Symbol | None, depth: int) -> None:
        t = node.type
        if t in ("lexical_declaration", "variable_declaration"):
            self._js_function_vars(node, outer, parent, depth)
            return
        if t == "type_declaration":  # Go: one or more type_spec
            self._go_types(node, parent, depth)
            return
        kind = self.spec.defs[t]
        name, member_qual = self._name(node)
        if not name:
            return
        if kind == "function" and parent is not None and parent.kind in _CLASSLIKE:
            kind = "method"
        qual = f"{parent.qualname}.{name}" if parent and not member_qual else (member_qual or name)
        body = node.child_by_field_name("body")
        sym = self._emit(kind, name, qual, node, outer, body, parent, depth)
        if t in self.spec.containers and body is not None and depth < MAX_MEMBER_DEPTH:
            container_sym = sym
            if t == "impl_item":  # members belong to the implemented type, not "impl X for Y"
                type_node = node.child_by_field_name("type")
                container_sym = Symbol(**{**asdict(sym), "qualname": _text(self.src, type_node) if type_node else sym.qualname})
            self.walk(body, container_sym, depth + 1)

    def _name(self, node) -> tuple[str, str]:
        """(display name, explicit qualname or '')."""
        t = node.type
        if t == "impl_item":
            ty = node.child_by_field_name("type")
            tr = node.child_by_field_name("trait")
            ty_s = _text(self.src, ty) if ty else "?"
            return (f"impl {_text(self.src, tr)} for {ty_s}" if tr else f"impl {ty_s}"), ""
        n = node.child_by_field_name("name")
        name = _text(self.src, n) if n is not None else ""
        if t == "method_declaration" and self.spec.name == "go":
            recv = node.child_by_field_name("receiver")
            recv_type = ""
            if recv is not None:
                for param in recv.named_children:
                    ty = param.child_by_field_name("type")
                    if ty is not None:
                        recv_type = re.sub(r"[\*\s]|\[.*\]", "", _text(self.src, ty))
            return name, (f"{recv_type}.{name}" if recv_type else name)
        if not name and t in ("function_declaration", "class_declaration") and node.parent is not None \
                and node.parent.type == "export_statement":
            return "default", ""
        return name, ""

    def _js_function_vars(self, node, outer, parent, depth) -> None:
        declarators = [c for c in node.named_children if c.type == "variable_declarator"]
        for decl in declarators:
            value = decl.child_by_field_name("value")
            name_node = decl.child_by_field_name("name")
            if value is None or name_node is None or value.type not in _FUNC_VALUES:
                continue
            name = _text(self.src, name_node)
            kind = "class" if value.type.startswith("class") else "function"
            qual = f"{parent.qualname}.{name}" if parent else name
            rng = outer if len(declarators) == 1 else decl
            self._emit(kind, name, qual, decl, rng, value.child_by_field_name("body"), parent, depth)

    def _go_types(self, node, parent, depth) -> None:
        specs = [c for c in node.named_children if c.type in ("type_spec", "type_alias")]
        for spec in specs:
            n = spec.child_by_field_name("name")
            if n is None:
                continue
            ty = spec.child_by_field_name("type")
            kind = {"struct_type": "struct", "interface_type": "interface"}.get(ty.type if ty else "", "type")
            name = _text(self.src, n)
            outer = node if len(specs) == 1 else spec
            body = ty if kind in ("struct", "interface") else None
            sym = self._emit(kind, name, name, spec, outer, body, parent, depth)
            if kind in ("struct", "interface"):
                sym.signature = _one_line(f"type {name} {kind}", SIGNATURE_CHARS)

    def _emit(self, kind, name, qual, node, outer, body, parent, depth) -> Symbol:
        start = outer.start_byte
        sig_end = body.start_byte if body is not None and body.start_byte > start else outer.end_byte
        sig = self.src[start:sig_end].decode("utf-8", errors="replace").rstrip()
        sig = re.sub(r"\s*[:{]\s*$", "", sig) if body is not None else sig.rstrip(";")
        sym = Symbol(
            kind=kind, name=name, qualname=qual, signature=_one_line(sig, SIGNATURE_CHARS),
            doc=self._doc(node, outer, body),
            start_line=outer.start_point.row + 1, end_line=outer.end_point.row + 1,
            def_line=node.start_point.row + 1, start_byte=outer.start_byte, end_byte=outer.end_byte,
            depth=depth, parent=parent.qualname if parent else None,
        )
        self.symbols.append(sym)
        return sym

    # -- docs ----------------------------------------------------------------------

    def _doc(self, node, outer, body) -> str:
        if self.spec.name == "python":
            if body is None or not body.named_children:
                return ""
            first = body.named_children[0]
            if first.type == "expression_statement" and first.named_children and first.named_children[0].type == "string":
                raw = _text(self.src, first.named_children[0])
                raw = re.sub(r'^[rRbBuUfF]*("""|\'\'\'|"|\')', "", raw)
                raw = re.sub(r'("""|\'\'\'|"|\')$', "", raw)
                return _first_sentence(raw)
            return ""
        comments = []
        prev = outer.prev_named_sibling
        row = outer.start_point.row
        while prev is not None and prev.type in self.spec.comment_types and prev.end_point.row >= row - 1:
            comments.append(_text(self.src, prev))
            row = prev.start_point.row
            prev = prev.prev_named_sibling
        if not comments:
            return ""
        text = "\n".join(reversed(comments))
        cleaned = []
        for line in text.splitlines():
            line = re.sub(r"^\s*(/\*\*?|\*/|\*|///?!?|//)\s?", "", line).replace("*/", "").strip()
            if line and not line.startswith("@"):
                cleaned.append(line)
        return _first_sentence("\n".join(cleaned))

    # -- imports -------------------------------------------------------------------

    def _imports(self, node) -> list[ImportStmt]:
        lang = self.spec.name
        line = node.start_point.row + 1
        text = _text(self.src, node)
        if lang == "go":
            specs = [d for d in _descendants(node) if d.type == "import_spec"]
            out = []
            for spec in specs:
                path_node = spec.child_by_field_name("path")
                alias_node = spec.child_by_field_name("name")
                path = _text(self.src, path_node).strip('"`') if path_node else ""
                if alias_node is not None:
                    alias = _text(self.src, alias_node)
                    names = ["*"] if alias in ("_", ".") else [alias]
                else:
                    parts = [p for p in path.split("/") if p]
                    last = parts[-1] if parts else path
                    if re.fullmatch(r"v\d+", last) and len(parts) > 1:
                        last = parts[-2]
                    names = [last.replace("-", "_")]
                out.append(ImportStmt(f"import {_text(self.src, spec)}", spec.start_point.row + 1, names))
            return out
        return [ImportStmt(text.strip(), line, _import_names(lang, text, node, self.src))]


def _descendants(node):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.named_children))


def _import_names(lang: str, text: str, node, src: bytes) -> list[str]:
    if lang == "python":
        names = []
        if node.type == "import_from_statement":
            if any(c.type == "wildcard_import" for c in node.named_children):
                return ["*"]
            for n in node.children_by_field_name("name"):
                if n.type == "aliased_import":
                    alias = n.child_by_field_name("alias")
                    names.append(_text(src, alias))
                else:
                    names.append(_text(src, n).split(".")[-1])
        else:
            for n in node.named_children:
                if n.type == "aliased_import":
                    names.append(_text(src, n.child_by_field_name("alias")))
                elif n.type == "dotted_name":
                    names.append(_text(src, n).split(".")[0])
        return names
    if lang in ("javascript", "typescript", "tsx"):
        names = []
        for d in _descendants(node):
            if d.type == "import_specifier":
                alias = d.child_by_field_name("alias") or d.child_by_field_name("name")
                names.append(_text(src, alias))
            elif d.type == "identifier" and d.parent is not None and d.parent.type in ("import_clause", "namespace_import"):
                names.append(_text(src, d))
        return names
    if lang == "java":
        body = re.sub(r"^import\s+(static\s+)?|;\s*$", "", text.strip())
        last = body.split(".")[-1].strip()
        return ["*"] if last == "*" else [last]
    if lang == "rust":
        body = re.sub(r"^(pub(\([^)]*\))?\s+)?use\s+|;\s*$", "", text.strip())
        names = []
        if "{" in body:
            prefix, _, rest = body.partition("{")
            prefix_last = prefix.rstrip(":").split("::")[-1]
            for item in rest.rstrip("}").split(","):
                item = item.strip()
                if not item:
                    continue
                if " as " in item:
                    names.append(item.split(" as ")[-1].strip())
                elif item == "self":
                    names.append(prefix_last)
                elif item == "*":
                    names.append("*")
                else:
                    names.append(item.split("::")[-1].strip("{} "))
        else:
            names.append(body.split(" as ")[-1].strip() if " as " in body else body.split("::")[-1])
        return names
    return []


def _first_sentence(text: str) -> str:
    for line in text.strip().splitlines():
        line = line.strip()
        if line:
            return _one_line(line, DOC_CHARS)
    return ""


def extract(src: bytes, lang: str) -> tuple[list[Symbol], list[ImportStmt]]:
    spec = SPECS[lang]
    tree = _parser(lang).parse(src)
    ex = _Extractor(spec, src)
    ex.walk(tree.root_node, None, 0)
    return ex.symbols, ex.imports


# ---------------------------------------------------------------------------- cache


class SymbolIndex:
    """Parse-on-demand with an ast_cache lookup keyed by (path, sha256, parser_version)."""

    def __init__(self, db: Database, counter: TokenCounter):
        self.db = db
        self.counter = counter

    def load(self, path: Path, data: bytes | None = None) -> tuple[FileSymbols, bytes]:
        lang = language_for(path)
        if lang is None:
            raise UnsupportedFile(f"no grammar for {path.suffix or path.name}")
        if data is None:
            size = path.stat().st_size
            if size > MAX_PARSE_BYTES:
                raise UnsupportedFile(f"{path.name} is {size // 1024} KB; files over {MAX_PARSE_BYTES // 1024} KB aren't parsed")
            data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        key_path = str(path.resolve())
        version = parser_version(lang)

        row = self.db.query_one(
            "SELECT symbols_json, source_tokens FROM ast_cache WHERE file_path = ? AND content_sha256 = ? AND parser_version = ?",
            (key_path, sha, version),
        ) or self.db.query_one(
            # Same content under another path (copy, rename, worktree): reuse the parse.
            "SELECT symbols_json, source_tokens FROM ast_cache WHERE content_sha256 = ? AND parser_version = ? LIMIT 1",
            (sha, version),
        )
        if row is not None:
            fs = _from_json(key_path, lang, sha, row["source_tokens"], row["symbols_json"])
            fs.cached = True
            return fs, data

        symbols, imports = extract(data, lang)
        text = data.decode("utf-8", errors="replace")
        fs = FileSymbols(key_path, lang, sha, text.count("\n") + 1, self.counter.count(text), symbols, imports)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM ast_cache WHERE file_path = ? AND content_sha256 != ?", (key_path, sha))
            conn.execute(
                """INSERT OR REPLACE INTO ast_cache
                   (file_path, content_sha256, language, symbols_json, source_tokens, parser_version)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (key_path, sha, lang, fs.to_json(), fs.source_tokens, version),
            )
        return fs, data


def _from_json(path: str, lang: str, sha: str, tokens: int, raw: str) -> FileSymbols:
    data: dict[str, Any] = json.loads(raw)
    return FileSymbols(
        path, lang, sha, int(data["lines"]), int(tokens),
        [Symbol(**s) for s in data["symbols"]],
        [ImportStmt(**i) for i in data["imports"]],
    )


def words_in(text: str) -> set[str]:
    return set(_WORD.findall(text))
