"""Tree-sitter compatible SyntaxNode builder, S-expression query compiler, and byte-span patcher."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class PatchConflictError(ValueError):
    """Raised when two BytePatch spans overlap in the same source buffer."""


@dataclass(frozen=True)
class BytePatch:
    """Surgical UTF-8 byte-span replacement with provenance metadata."""

    start_byte: int
    end_byte: int
    replacement: str
    rule_id: str
    description: str = ""

    def __post_init__(self) -> None:
        if self.start_byte < 0 or self.end_byte < self.start_byte:
            raise ValueError(f"Invalid byte span [{self.start_byte}, {self.end_byte})")


@dataclass
class SyntaxNode:
    """Unified concrete/abstract syntax node mirroring Tree-sitter node semantics."""

    kind: str
    start_byte: int
    end_byte: int
    start_point: Tuple[int, int]
    end_point: Tuple[int, int]
    text: str
    children: List["SyntaxNode"] = field(default_factory=list)
    fields: Dict[str, List["SyntaxNode"]] = field(default_factory=dict)

    def walk(self) -> Iterable["SyntaxNode"]:
        yield self
        for child in self.children:
            yield from child.walk()

    def child_by_field(self, field_name: str) -> Optional["SyntaxNode"]:
        items = self.fields.get(field_name)
        return items[0] if items else None


def _compute_line_offsets(source_bytes: bytes) -> List[int]:
    lines = source_bytes.splitlines(keepends=True)
    offsets: List[int] = []
    acc = 0
    for line in lines:
        offsets.append(acc)
        acc += len(line)
    if not offsets:
        offsets.append(0)
    return offsets


def _byte_span_for_ast(node: ast.AST, line_offsets: List[int], total_len: int) -> Tuple[int, int, Tuple[int, int], Tuple[int, int]]:
    lineno = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if lineno is None or col is None or end_lineno is None or end_col is None:
        return 0, total_len, (0, 0), (0, 0)
    s_line = max(0, min(lineno - 1, len(line_offsets) - 1))
    e_line = max(0, min(end_lineno - 1, len(line_offsets) - 1))
    start_b = max(0, min(line_offsets[s_line] + col, total_len))
    end_b = max(start_b, min(line_offsets[e_line] + end_col, total_len))
    return start_b, end_b, (lineno - 1, col), (end_lineno - 1, end_col)


def _find_subspan(source_bytes: bytes, parent_start: int, parent_end: int, token_text: str, from_right: bool = False) -> Tuple[int, int]:
    needle = token_text.encode("utf-8")
    hay = source_bytes[parent_start:parent_end]
    idx = hay.rfind(needle) if from_right else hay.find(needle)
    if idx == -1:
        return parent_start, parent_start
    return parent_start + idx, parent_start + idx + len(needle)


def _byte_to_point(line_offsets: List[int], offset: int) -> Tuple[int, int]:
    row = 0
    for idx, line_start in enumerate(line_offsets):
        if line_start <= offset:
            row = idx
        else:
            break
    return row, offset - line_offsets[row]


class PythonSyntaxTree:
    """Builds a Tree-sitter vocabulary SyntaxNode tree from Python source."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.source_bytes = source.encode("utf-8")
        self.line_offsets = _compute_line_offsets(self.source_bytes)
        self.ast_root = ast.parse(source)
        self.root = self._convert_node(self.ast_root)

    def _slice_text(self, start_b: int, end_b: int) -> str:
        return self.source_bytes[start_b:end_b].decode("utf-8", errors="replace")

    def _make_leaf(self, kind: str, start_b: int, end_b: int) -> SyntaxNode:
        return SyntaxNode(
            kind=kind,
            start_byte=start_b,
            end_byte=end_b,
            start_point=_byte_to_point(self.line_offsets, start_b),
            end_point=_byte_to_point(self.line_offsets, end_b),
            text=self._slice_text(start_b, end_b),
        )

    def _convert_node(self, node: ast.AST) -> SyntaxNode:
        sb, eb, sp, ep = _byte_span_for_ast(node, self.line_offsets, len(self.source_bytes))
        fields: Dict[str, List[SyntaxNode]] = {}
        children: List[SyntaxNode] = []

        if isinstance(node, ast.Module):
            kind = "module"
            for stmt in node.body:
                c = self._convert_stmt_with_decorators(stmt)
                children.append(c)
            return SyntaxNode(kind, 0, len(self.source_bytes), (0, 0), _byte_to_point(self.line_offsets, len(self.source_bytes)), self.source, children, fields)

        if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
            kind = "function_definition"
            ns, ne = _find_subspan(self.source_bytes, sb, eb, node.name)
            name_node = self._make_leaf("identifier", ns, ne)
            fields["name"] = [name_node]
            children.append(name_node)
            for stmt in node.body:
                c = self._convert_stmt_with_decorators(stmt)
                children.append(c)
                fields.setdefault("body", []).append(c)
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.ClassDef):
            kind = "class_definition"
            ns, ne = _find_subspan(self.source_bytes, sb, eb, node.name)
            name_node = self._make_leaf("identifier", ns, ne)
            fields["name"] = [name_node]
            children.append(name_node)
            for base in node.bases:
                b_node = self._convert_node(base)
                children.append(b_node)
                fields.setdefault("superclasses", []).append(b_node)
            for stmt in node.body:
                c = self._convert_stmt_with_decorators(stmt)
                children.append(c)
                fields.setdefault("body", []).append(c)
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.ImportFrom):
            kind = "import_from_statement"
            mod_name = ("." * node.level) + (node.module or "")
            if mod_name:
                ms, me = _find_subspan(self.source_bytes, sb, eb, mod_name)
                mod_node = self._make_leaf("dotted_name", ms, me)
                fields["module_name"] = [mod_node]
                children.append(mod_node)
            for alias in node.names:
                as_s, as_e = _find_subspan(self.source_bytes, sb, eb, alias.name)
                a_node = self._make_leaf("dotted_name", as_s, as_e)
                fields.setdefault("name", []).append(a_node)
                children.append(a_node)
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.Import):
            kind = "import_statement"
            for alias in node.names:
                as_s, as_e = _find_subspan(self.source_bytes, sb, eb, alias.name)
                a_node = self._make_leaf("dotted_name", as_s, as_e)
                fields.setdefault("name", []).append(a_node)
                children.append(a_node)
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.Call):
            kind = "call"
            fn_node = self._convert_node(node.func)
            fields["function"] = [fn_node]
            children.append(fn_node)
            for arg in node.args:
                an = self._convert_node(arg)
                fields.setdefault("arguments", []).append(an)
                children.append(an)
            for kw in node.keywords:
                kn = self._convert_node(kw.value)
                fields.setdefault("arguments", []).append(kn)
                children.append(kn)
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.Attribute):
            kind = "attribute"
            obj_node = self._convert_node(node.value)
            attr_s, attr_e = _find_subspan(self.source_bytes, obj_node.end_byte, eb, node.attr, from_right=True)
            attr_node = self._make_leaf("identifier", attr_s, attr_e)
            fields["object"] = [obj_node]
            fields["attribute"] = [attr_node]
            children.extend([obj_node, attr_node])
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.Name):
            return SyntaxNode("identifier", sb, eb, sp, ep, self._slice_text(sb, eb), [], {})

        if isinstance(node, ast.Subscript):
            kind = "subscript"
            val_node = self._convert_node(node.value)
            sl_node = self._convert_node(node.slice)
            fields["value"] = [val_node]
            fields["subscript"] = [sl_node]
            children.extend([val_node, sl_node])
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.BinOp):
            kind = "binary_operator"
            left_n = self._convert_node(node.left)
            right_n = self._convert_node(node.right)
            fields["left"] = [left_n]
            fields["right"] = [right_n]
            children.extend([left_n, right_n])
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.Assign):
            kind = "assignment"
            for tgt in node.targets:
                tn = self._convert_node(tgt)
                fields.setdefault("left", []).append(tn)
                children.append(tn)
            vn = self._convert_node(node.value)
            fields["right"] = [vn]
            children.append(vn)
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        if isinstance(node, ast.AnnAssign):
            kind = "assignment"
            tn = self._convert_node(node.target)
            an = self._convert_node(node.annotation)
            fields["left"] = [tn]
            fields["type"] = [an]
            children.extend([tn, an])
            if node.value is not None:
                vn = self._convert_node(node.value)
                fields["right"] = [vn]
                children.append(vn)
            return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

        kind = _camel_to_snake(type(node).__name__)
        for child in ast.iter_child_nodes(node):
            children.append(self._convert_node(child))
        return SyntaxNode(kind, sb, eb, sp, ep, self._slice_text(sb, eb), children, fields)

    def _convert_stmt_with_decorators(self, stmt: ast.AST) -> SyntaxNode:
        decs = getattr(stmt, "decorator_list", None)
        if decs:
            main_node = self._convert_node(stmt)
            dec_nodes: List[SyntaxNode] = []
            for d in decs:
                ds, de, dp_s, dp_e = _byte_span_for_ast(d, self.line_offsets, len(self.source_bytes))
                at_pos = self.source_bytes.rfind(b"@", 0, ds + 1)
                start_b = at_pos if at_pos != -1 else ds
                inner = self._convert_node(d)
                dec_nodes.append(
                    SyntaxNode(
                        kind="decorator",
                        start_byte=start_b,
                        end_byte=de,
                        start_point=_byte_to_point(self.line_offsets, start_b),
                        end_point=dp_e,
                        text=self._slice_text(start_b, de),
                        children=[inner],
                        fields={},
                    )
                )
            full_s = dec_nodes[0].start_byte
            full_e = main_node.end_byte
            return SyntaxNode(
                kind="decorated_definition",
                start_byte=full_s,
                end_byte=full_e,
                start_point=dec_nodes[0].start_point,
                end_point=main_node.end_point,
                text=self._slice_text(full_s, full_e),
                children=dec_nodes + [main_node],
                fields={"definition": [main_node]},
            )
        return self._convert_node(stmt)


def _camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


@dataclass
class _Predicate:
    op: str
    capture: str
    arg: str


@dataclass
class _PatternNode:
    kind: str  # "_" matches any node kind
    field_children: List[Tuple[Optional[str], "_PatternNode"]] = field(default_factory=list)
    captures: List[str] = field(default_factory=list)
    predicates: List[_Predicate] = field(default_factory=list)


class SExprQuery:
    """Compiles and executes Tree-sitter style S-expression queries on SyntaxNode trees."""

    _TOKEN_RE = re.compile(
        r'\s*(?:;[^\n]*\n|\(|\)|"[^"\\]*(?:\\.[^"\\]*)*"|#[a-zA-Z_?-]+|@[a-zA-Z_][a-zA-Z0-9_]*|[a-zA-Z_][a-zA-Z0-9_]*:|[^\s()"]+)'
    )

    def __init__(self, pattern_source: str, pattern: _PatternNode) -> None:
        self.pattern_source = pattern_source
        self.pattern = pattern

    @classmethod
    def compile(cls, pattern_source: str) -> "SExprQuery":
        tokens = cls._tokenize(pattern_source)
        pos = 0

        def parse_node() -> _PatternNode:
            nonlocal pos
            if pos >= len(tokens) or tokens[pos] != "(":
                raise ValueError(f"Expected '(' at token {pos}: {tokens[pos:]}")
            pos += 1
            if pos >= len(tokens):
                raise ValueError("Unexpected EOF inside S-expression")
            kind = tokens[pos]
            pos += 1
            pnode = _PatternNode(kind=kind)
            pending_field: Optional[str] = None
            while pos < len(tokens) and tokens[pos] != ")":
                tok = tokens[pos]
                if tok.endswith(":") and not tok.startswith('"'):
                    pending_field = tok[:-1]
                    pos += 1
                elif tok == "(":
                    if pos + 1 < len(tokens) and tokens[pos + 1].startswith("#"):
                        pred = parse_predicate()
                        pnode.predicates.append(pred)
                    else:
                        child_pat = parse_node()
                        pnode.field_children.append((pending_field, child_pat))
                        pending_field = None
                elif tok.startswith("@"):
                    pnode.captures.append(tok[1:])
                    pos += 1
                else:
                    raise ValueError(f"Unexpected token {tok!r} in S-expression")
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("Unclosed '(' in S-expression")
            pos += 1
            while pos < len(tokens) and tokens[pos].startswith("@"):
                pnode.captures.append(tokens[pos][1:])
                pos += 1
            return pnode

        def parse_predicate() -> _Predicate:
            nonlocal pos
            pos += 1  # skip '('
            op = tokens[pos]
            pos += 1
            cap = tokens[pos].lstrip("@")
            pos += 1
            arg = tokens[pos]
            if arg.startswith('"') and arg.endswith('"'):
                arg = bytes(arg[1:-1], "utf-8").decode("unicode_escape")
            pos += 1
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("Malformed predicate; expected ')'")
            pos += 1
            return _Predicate(op=op, capture=cap, arg=arg)

        root_pat = parse_node()
        return cls(pattern_source, root_pat)

    @classmethod
    def _tokenize(cls, text: str) -> List[str]:
        tokens: List[str] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i].isspace():
                i += 1
                continue
            if text[i] == ";":
                nl = text.find("\n", i)
                i = n if nl == -1 else nl + 1
                continue
            if text[i] in ("(", ")"):
                tokens.append(text[i])
                i += 1
                continue
            if text[i] == '"':
                j = i + 1
                while j < n:
                    if text[j] == "\\" and j + 1 < n:
                        j += 2
                    elif text[j] == '"':
                        j += 1
                        break
                    else:
                        j += 1
                tokens.append(text[i:j])
                i = j
                continue
            j = i
            while j < n and not text[j].isspace() and text[j] not in ("(", ")"):
                j += 1
            tokens.append(text[i:j])
            i = j
        return tokens

    def captures(self, root: SyntaxNode) -> List[Dict[str, SyntaxNode]]:
        results: List[Dict[str, SyntaxNode]] = []
        for node in root.walk():
            env: Dict[str, SyntaxNode] = {}
            if self._match(self.pattern, node, env):
                results.append(env)
        return results

    def _match(self, pat: _PatternNode, node: SyntaxNode, env: Dict[str, SyntaxNode]) -> bool:
        if pat.kind != "_" and node.kind != pat.kind:
            return False
        local_env = dict(env)
        for cap in pat.captures:
            local_env[cap] = node
        for field_name, child_pat in pat.field_children:
            candidates = node.fields.get(field_name, []) if field_name else node.children
            matched_child = False
            for cand in candidates:
                trial_env = dict(local_env)
                if self._match(child_pat, cand, trial_env):
                    local_env = trial_env
                    matched_child = True
                    break
            if not matched_child:
                return False
        for pred in pat.predicates:
            target_node = local_env.get(pred.capture)
            if target_node is None:
                return False
            if pred.op == "#eq?" and target_node.text != pred.arg:
                return False
            if pred.op == "#not-eq?" and target_node.text == pred.arg:
                return False
            if pred.op == "#match?" and re.search(pred.arg, target_node.text) is None:
                return False
        env.clear()
        env.update(local_env)
        return True


def load_scm_rules(scm_text: str) -> Dict[str, SExprQuery]:
    """Parses a multi-rule .scm file keyed by `; Rule N: <rule_id>` headers."""
    rules: Dict[str, SExprQuery] = {}
    current_id: Optional[str] = None
    buf: List[str] = []
    for line in scm_text.splitlines():
        m = re.match(r"^\s*;\s*Rule\s+\d+:\s*([a-zA-Z0-9_]+)", line)
        if m:
            if current_id and any(l.strip() and not l.strip().startswith(";") for l in buf):
                rules[current_id] = SExprQuery.compile("\n".join(buf))
            current_id = m.group(1)
            buf = []
        else:
            buf.append(line)
    if current_id and any(l.strip() and not l.strip().startswith(";") for l in buf):
        rules[current_id] = SExprQuery.compile("\n".join(buf))
    return rules


def apply_byte_patches(source: str, patches: Sequence[BytePatch]) -> str:
    """Applies non-overlapping UTF-8 byte patches in descending byte order."""
    if not patches:
        return source
    ordered_asc = sorted(patches, key=lambda p: (p.start_byte, p.end_byte))
    for i in range(1, len(ordered_asc)):
        prev = ordered_asc[i - 1]
        curr = ordered_asc[i]
        if curr.start_byte < prev.end_byte:
            raise PatchConflictError(
                f"Overlapping patches: {prev.rule_id}[{prev.start_byte}:{prev.end_byte}] vs "
                f"{curr.rule_id}[{curr.start_byte}:{curr.end_byte}]"
            )
    buf = bytearray(source.encode("utf-8"))
    for patch in reversed(ordered_asc):
        buf[patch.start_byte : patch.end_byte] = patch.replacement.encode("utf-8")
    return buf.decode("utf-8")


def compute_mccabe_complexity(source: str) -> Tuple[int, Dict[str, int]]:
    """Computes module-total and per-function McCabe cyclomatic complexity from AST branches."""
    tree = ast.parse(source)
    branch_types = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.ExceptHandler,
        ast.With,
        ast.AsyncWith,
        ast.IfExp,
        ast.comprehension,
    )
    per_fn: Dict[str, int] = {}

    def _fn_complexity(fn_node: ast.AST) -> int:
        c = 1
        for sub in ast.walk(fn_node):
            if isinstance(sub, branch_types):
                c += 1
            elif isinstance(sub, ast.BoolOp):
                c += max(0, len(sub.values) - 1)
        return c

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            per_fn[node.name] = _fn_complexity(node)

    total = _fn_complexity(tree)
    return total, per_fn


def compute_ast_preservation_score(before_src: str, after_src: str) -> float:
    """Computes cosine similarity of normalized AST node-kind histograms in [0, 1]."""
    t1 = ast.parse(before_src)
    t2 = ast.parse(after_src)
    counts1: Dict[str, int] = {}
    counts2: Dict[str, int] = {}
    for n in ast.walk(t1):
        k = type(n).__name__
        counts1[k] = counts1.get(k, 0) + 1
    for n in ast.walk(t2):
        k = type(n).__name__
        counts2[k] = counts2.get(k, 0) + 1
    keys = sorted(set(counts1) | set(counts2))
    if not keys:
        return 1.0
    dot = sum(counts1.get(k, 0) * counts2.get(k, 0) for k in keys)
    n1 = sum(v * v for v in counts1.values()) ** 0.5
    n2 = sum(v * v for v in counts2.values()) ** 0.5
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, dot / (n1 * n2))))
