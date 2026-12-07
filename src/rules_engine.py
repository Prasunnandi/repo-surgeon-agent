"""Semantic AST migration engine powered by Tree-sitter S-expression queries and surgical byte patching."""

from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.ast_parser import (
    BytePatch,
    PythonSyntaxTree,
    SExprQuery,
    SyntaxNode,
    apply_byte_patches,
    load_scm_rules,
)

DEFAULT_SCM_PATH = Path(__file__).resolve().parent.parent / "queries" / "python_migrations.scm"

PEP585_TYPE_MAP: Dict[str, str] = {
    "List": "list",
    "Dict": "dict",
    "Set": "set",
    "Tuple": "tuple",
    "FrozenSet": "frozenset",
    "Type": "type",
}
PEP604_SYMBOLS: Set[str] = {"Optional", "Union"}
LEGACY_TYPING_SYMBOLS: Set[str] = set(PEP585_TYPE_MAP) | PEP604_SYMBOLS

COLLECTIONS_ABC_SYMBOLS: Set[str] = {
    "Awaitable",
    "ByteString",
    "Callable",
    "Collection",
    "Container",
    "Coroutine",
    "Generator",
    "Hashable",
    "ItemsView",
    "Iterable",
    "Iterator",
    "KeysView",
    "Mapping",
    "MappingView",
    "MutableMapping",
    "MutableSequence",
    "MutableSet",
    "Reversible",
    "Sequence",
    "Set",
    "Sized",
    "ValuesView",
    "AsyncGenerator",
    "AsyncIterable",
    "AsyncIterator",
}

UNITTEST_ASSERT_MAP: Dict[str, str] = {
    "assertEquals": "assertEqual",
    "assertNotEquals": "assertNotEqual",
    "assertAlmostEquals": "assertAlmostEqual",
    "assertNotAlmostEquals": "assertNotAlmostEqual",
    "assertRegexpMatches": "assertRegex",
    "assertRaisesRegexp": "assertRaisesRegex",
}

PYDANTIC_CONFIG_KEY_MAP: Dict[str, str] = {
    "orm_mode": "from_attributes",
    "allow_population_by_field_name": "populate_by_name",
    "anystr_strip_whitespace": "str_strip_whitespace",
    "anystr_lower": "str_to_lower",
    "max_anystr_length": "str_max_length",
    "min_anystr_length": "str_min_length",
    "validate_all": "validate_default",
    "extra": "extra",
    "frozen": "frozen",
    "validate_assignment": "validate_assignment",
    "arbitrary_types_allowed": "arbitrary_types_allowed",
    "use_enum_values": "use_enum_values",
    "populate_by_name": "populate_by_name",
    "from_attributes": "from_attributes",
    "title": "title",
    "alias_generator": "alias_generator",
    "ignored_types": "ignored_types",
}

KNOWN_NON_PYDANTIC_BASES: Set[str] = {
    "dict",
    "list",
    "set",
    "tuple",
    "str",
    "int",
    "float",
    "object",
    "Exception",
    "TestCase",
    "Response",
    "HTTPClient",
}

HTTP_CALL_BASES: Set[str] = {"requests", "httpx", "urllib", "aiohttp", "session", "client"}

RULE_METADATA: Dict[str, str] = {
    "pydantic_v1_dict_to_model_dump": "Migrate Pydantic v1 .dict(...) to v2 .model_dump(...)",
    "pydantic_v1_parse_obj_to_model_validate": "Migrate Pydantic v1 .parse_obj(...) to v2 .model_validate(...)",
    "pydantic_v1_json_to_model_dump_json": "Migrate Pydantic v1 .json(...) to v2 .model_dump_json(...)",
    "legacy_typing_import": "Modernize typing.List/Dict/Optional/Union to PEP 585 & PEP 604",
    "collections_abc_import": "Move ABC imports from collections to collections.abc (Python 3.10+)",
    "deprecated_unittest_assertions": "Replace deprecated unittest assertEquals/assertRegexpMatches methods",
    "pydantic_v1_validator_decorator": "Migrate Pydantic v1 @validator to v2 @field_validator + @classmethod",
    "pydantic_v1_inner_config_class": "Migrate Pydantic v1 inner class Config to model_config = ConfigDict(...)",
}


@dataclass(frozen=True)
class RuleMatch:
    """Single S-expression query match annotated with source coordinates."""

    rule_id: str
    start_byte: int
    end_byte: int
    start_line: int
    end_line: int
    captures: Dict[str, str]


@dataclass
class FileMigrationResult:
    """Result of applying AST migration rules to a single source file."""

    file_path: str
    original_source: str
    migrated_source: str
    patches: List[BytePatch] = field(default_factory=list)
    rules_applied: List[str] = field(default_factory=list)
    skipped_false_positives: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    unified_diff: str = ""
    discovered_pydantic_models: Set[str] = field(default_factory=set)

    @property
    def changed(self) -> bool:
        return self.original_source != self.migrated_source


def _span_from_ast(node: ast.AST, line_offsets: List[int], total_len: int) -> Tuple[int, int]:
    lineno = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if lineno is None or col is None or end_lineno is None or end_col is None:
        return 0, 0
    s_line = max(0, min(lineno - 1, len(line_offsets) - 1))
    e_line = max(0, min(end_lineno - 1, len(line_offsets) - 1))
    sb = max(0, min(line_offsets[s_line] + col, total_len))
    eb = max(sb, min(line_offsets[e_line] + end_col, total_len))
    return sb, eb


def _compute_line_offsets(source_bytes: bytes) -> List[int]:
    lines = source_bytes.splitlines(keepends=True)
    offsets: List[int] = []
    acc = 0
    for line in lines:
        offsets.append(acc)
        acc += len(line)
    return offsets or [0]


def _attr_chain(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _attr_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _has_future_annotations(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            if any(alias.name == "annotations" for alias in stmt.names):
                return True
    return False


class _PydanticScopeAnalyzer:
    """Lightweight intra-module type & inheritance analyzer to guard Pydantic method rewrites."""

    def __init__(self, tree: ast.Module, external_pydantic_models: Optional[Set[str]] = None) -> None:
        self.tree = tree
        self.external_models: Set[str] = set(external_pydantic_models or set())
        self.pydantic_imports: Set[str] = set()
        self.pydantic_aliases: Set[str] = set()
        self.local_pydantic_models: Set[str] = set()
        self.local_non_pydantic_classes: Set[str] = set()
        self.imported_pydantic_aliases: Dict[str, str] = {}
        self.class_parents: Dict[int, ast.ClassDef] = {}
        self.fn_to_class: Dict[int, ast.ClassDef] = {}
        self.var_types_by_scope: Dict[int, Dict[str, str]] = {}
        self.non_pydantic_vars: Set[str] = {"resp", "response", "res", "http_resp", "r"}
        self._analyze()

    def _analyze(self) -> None:
        # Pass 1: imports and class definitions
        for stmt in self.tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name == "pydantic":
                        self.pydantic_aliases.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ""
                if mod == "pydantic" or mod.startswith("pydantic."):
                    for alias in stmt.names:
                        self.pydantic_imports.add(alias.asname or alias.name)
                for alias in stmt.names:
                    cand = f"{mod}.{alias.name}".strip(".")
                    if alias.name in self.external_models or cand in self.external_models:
                        local_name = alias.asname or alias.name
                        self.imported_pydantic_aliases[local_name] = alias.name
                        self.local_pydantic_models.add(local_name)

        # Iterative fixed-point for class inheritance (handles subclasses of BaseModel subclasses, including nested classes)
        class_defs = [n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef)]
        known_bases = {"BaseModel"} | {f"{p}.BaseModel" for p in self.pydantic_aliases} | set(self.imported_pydantic_aliases)
        if "BaseModel" in self.pydantic_imports:
            known_bases.add("BaseModel")

        changed = True
        while changed:
            changed = False
            for cls in class_defs:
                if cls.name in self.local_pydantic_models:
                    continue
                base_names = [_attr_chain(b) or "" for b in cls.bases]
                if any(bn in known_bases or bn in self.local_pydantic_models or bn in self.external_models for bn in base_names):
                    self.local_pydantic_models.add(cls.name)
                    known_bases.add(cls.name)
                    changed = True

        for cls in class_defs:
            if cls.name not in self.local_pydantic_models:
                self.local_non_pydantic_classes.add(cls.name)
            for item in cls.body:
                self.class_parents[id(item)] = cls
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.fn_to_class[id(item)] = cls

        # Pass 2: collect simple variable types per scope (module + each function)
        self._collect_scope_vars(self.tree, scope_id=id(self.tree))
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._collect_scope_vars(node, scope_id=id(node))

    @property
    def all_known_models(self) -> Set[str]:
        return self.local_pydantic_models | self.external_models

    def _collect_scope_vars(self, scope_node: ast.AST, scope_id: int) -> None:
        vmap: Dict[str, str] = {}
        if isinstance(scope_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = list(scope_node.args.posonlyargs) + list(scope_node.args.args) + list(scope_node.args.kwonlyargs)
            for idx, arg in enumerate(all_args):
                if idx == 0 and arg.arg in ("self", "cls") and id(scope_node) in self.fn_to_class:
                    vmap[arg.arg] = self.fn_to_class[id(scope_node)].name
                elif arg.annotation is not None:
                    ann_name = self._annotation_type_name(arg.annotation)
                    if ann_name:
                        vmap[arg.arg] = ann_name

        body = getattr(scope_node, "body", [])
        for stmt in body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    inferred = self._infer_expr_type(sub.value, vmap)
                    if inferred:
                        vmap[sub.targets[0].id] = inferred
                elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                    ann_name = self._annotation_type_name(sub.annotation)
                    if ann_name:
                        vmap[sub.target.id] = ann_name
                    elif sub.value is not None:
                        inferred = self._infer_expr_type(sub.value, vmap)
                        if inferred:
                            vmap[sub.target.id] = inferred
        self.var_types_by_scope[scope_id] = vmap

    def _annotation_type_name(self, ann: ast.AST) -> Optional[str]:
        if isinstance(ann, ast.Name):
            return ann.id
        if isinstance(ann, ast.Attribute):
            return ann.attr
        if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
            if ann.value.id in ("Optional",):
                return self._annotation_type_name(ann.slice)
        return None

    def _infer_expr_type(self, expr: ast.AST, vmap: Dict[str, str]) -> Optional[str]:
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Name):
                return expr.func.id
            if isinstance(expr.func, ast.Attribute):
                chain = _attr_chain(expr.func) or ""
                root = chain.split(".", 1)[0]
                if root in HTTP_CALL_BASES or expr.func.attr in ("get", "post", "put", "delete", "patch", "request"):
                    return "HTTPResponse"
                if expr.func.attr in ("parse_obj", "model_validate"):
                    if isinstance(expr.func.value, ast.Name):
                        return expr.func.value.id
                    if isinstance(expr.func.value, ast.Attribute):
                        return expr.func.value.attr
                if expr.func.attr in self.all_known_models:
                    return expr.func.attr
        if isinstance(expr, ast.Dict):
            return "dict"
        if isinstance(expr, ast.List):
            return "list"
        if isinstance(expr, ast.Name):
            return vmap.get(expr.id)
        return None

    def classify_receiver(self, call_node: ast.Call, enclosing_scope_id: int, method_name: str) -> str:
        """Return 'pydantic', 'non_pydantic', or 'ambiguous' for a method call receiver."""
        if not isinstance(call_node.func, ast.Attribute):
            return "ambiguous"
        recv = call_node.func.value
        scope_vars = dict(self.var_types_by_scope.get(id(self.tree), {}))
        scope_vars.update(self.var_types_by_scope.get(enclosing_scope_id, {}))

        # Direct constructor or chained call: User(...).dict() or requests.get(...).json()
        if isinstance(recv, ast.Call):
            inferred = self._infer_expr_type(recv, scope_vars)
            if inferred in self.all_known_models:
                return "pydantic"
            if inferred in self.local_non_pydantic_classes or inferred in ("HTTPResponse", "dict", "list") or inferred in KNOWN_NON_PYDANTIC_BASES:
                return "non_pydantic"
            chain = _attr_chain(recv.func) or ""
            if any(chain.startswith(b + ".") or chain == b for b in HTTP_CALL_BASES):
                return "non_pydantic"

        # Class-level call: User.parse_obj(data)
        if isinstance(recv, ast.Name):
            if recv.id in self.all_known_models:
                return "pydantic"
            if recv.id in self.local_non_pydantic_classes or recv.id in HTTP_CALL_BASES or recv.id in KNOWN_NON_PYDANTIC_BASES:
                return "non_pydantic"
            var_type = scope_vars.get(recv.id)
            if var_type in self.all_known_models:
                return "pydantic"
            if var_type in self.local_non_pydantic_classes or var_type in ("HTTPResponse", "dict", "list"):
                return "non_pydantic"
            if recv.id in self.non_pydantic_vars and method_name == "json":
                return "non_pydantic"

        if isinstance(recv, ast.Attribute):
            chain = _attr_chain(recv) or ""
            root = chain.split(".", 1)[0]
            if root in HTTP_CALL_BASES or recv.attr in ("response", "resp"):
                return "non_pydantic"
            if recv.attr in self.all_known_models:
                return "pydantic"

        if method_name == "parse_obj":
            # parse_obj is almost uniquely Pydantic v1 unless receiver is known non-Pydantic
            return "pydantic" if (self.pydantic_imports or self.pydantic_aliases or self.all_known_models) else "ambiguous"

        return "ambiguous"


def _build_parent_scope_map(tree: ast.Module) -> Dict[int, int]:
    """Maps id(ast_node) -> id(enclosing FunctionDef/AsyncFunctionDef or Module)."""
    scope_map: Dict[int, int] = {}

    def visit(node: ast.AST, current_scope: int) -> None:
        scope_map[id(node)] = current_scope
        next_scope = id(node) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else current_scope
        for child in ast.iter_child_nodes(node):
            visit(child, next_scope)

    visit(tree, id(tree))
    return scope_map


class MigrationRuleEngine:
    """Applies Tree-sitter .scm rules and semantic AST rewrites to Python source files."""

    def __init__(self, scm_path: Optional[Path] = None, strict_type_guard: bool = True) -> None:
        self.scm_path = scm_path or DEFAULT_SCM_PATH
        self.strict_type_guard = strict_type_guard
        self.queries: Dict[str, SExprQuery] = load_scm_rules(self.scm_path.read_text(encoding="utf-8"))

    def scan_matches(self, source: str) -> List[RuleMatch]:
        """Executes every loaded .scm SExprQuery on source and returns structured matches."""
        syntax_tree = PythonSyntaxTree(source)
        matches: List[RuleMatch] = []
        for rule_id, query in self.queries.items():
            for env in query.captures(syntax_tree.root):
                root_cap = next(iter(env.values()), None)
                if root_cap is None:
                    continue
                # Prefer outermost capture in env (largest byte span)
                primary = max(env.values(), key=lambda n: n.end_byte - n.start_byte)
                matches.append(
                    RuleMatch(
                        rule_id=rule_id,
                        start_byte=primary.start_byte,
                        end_byte=primary.end_byte,
                        start_line=primary.start_point[0] + 1,
                        end_line=primary.end_point[0] + 1,
                        captures={k: v.text for k, v in env.items()},
                    )
                )
        return matches

    def migrate_file(
        self,
        file_path: str,
        source: str,
        external_pydantic_models: Optional[Set[str]] = None,
    ) -> FileMigrationResult:
        """Detects migration targets, verifies semantic guards, and applies non-overlapping BytePatches."""
        tree = ast.parse(source)
        source_bytes = source.encode("utf-8")
        line_offsets = _compute_line_offsets(source_bytes)
        total_len = len(source_bytes)
        syntax_tree = PythonSyntaxTree(source)
        scope_map = _build_parent_scope_map(tree)
        analyzer = _PydanticScopeAnalyzer(tree, external_pydantic_models=external_pydantic_models)
        has_future_ann = _has_future_annotations(tree)

        patches: List[BytePatch] = []
        applied_rules: Set[str] = set()
        skipped_fp: List[str] = []
        warnings: List[str] = []

        pydantic_needed_imports: Set[str] = set()
        pydantic_remove_imports: Set[str] = set()
        used_typing_legacy: Set[str] = set()

        # Index AST Call nodes by byte span for semantic guard cross-referencing
        call_by_span: Dict[Tuple[int, int], ast.Call] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                call_by_span[_span_from_ast(node, line_offsets, total_len)] = node

        # ------------------------------------------------------------------
        # Rules 1, 2, 3: Pydantic v1 .dict() / .parse_obj() / .json()
        # ------------------------------------------------------------------
        method_rule_map = {
            "pydantic_v1_dict_to_model_dump": ("dict", "model_dump"),
            "pydantic_v1_parse_obj_to_model_validate": ("parse_obj", "model_validate"),
            "pydantic_v1_json_to_model_dump_json": ("json", "model_dump_json"),
        }
        for rule_id, (old_m, new_m) in method_rule_map.items():
            query = self.queries.get(rule_id)
            if not query:
                continue
            for env in query.captures(syntax_tree.root):
                target_call = env.get("target_call")
                method_node = env.get("method")
                if not target_call or not method_node or method_node.text != old_m:
                    continue
                ast_call = call_by_span.get((target_call.start_byte, target_call.end_byte))
                if ast_call is None:
                    continue
                enclosing_scope = scope_map.get(id(ast_call), id(tree))
                verdict = analyzer.classify_receiver(ast_call, enclosing_scope, old_m)
                if verdict == "non_pydantic":
                    skipped_fp.append(
                        f"{rule_id}@L{method_node.start_point[0] + 1}: skipped non-Pydantic receiver `{target_call.text}`"
                    )
                    continue
                if verdict == "ambiguous" and self.strict_type_guard:
                    # Allow only if module explicitly defines/imports Pydantic models and receiver isn't ambiguous HTTP/container
                    if not analyzer.all_known_models and not analyzer.pydantic_imports:
                        skipped_fp.append(
                            f"{rule_id}@L{method_node.start_point[0] + 1}: skipped untyped `{target_call.text}` without Pydantic scope"
                        )
                        continue
                patches.append(
                    BytePatch(
                        start_byte=method_node.start_byte,
                        end_byte=method_node.end_byte,
                        replacement=new_m,
                        rule_id=rule_id,
                        description=f".{old_m}() -> .{new_m}()",
                    )
                )
                applied_rules.add(rule_id)

        # ------------------------------------------------------------------
        # Rule 6: deprecated unittest assertions
        # ------------------------------------------------------------------
        assert_query = self.queries.get("deprecated_unittest_assertions")
        if assert_query:
            for env in assert_query.captures(syntax_tree.root):
                method_node = env.get("method")
                if method_node and method_node.text in UNITTEST_ASSERT_MAP:
                    new_name = UNITTEST_ASSERT_MAP[method_node.text]
                    patches.append(
                        BytePatch(
                            start_byte=method_node.start_byte,
                            end_byte=method_node.end_byte,
                            replacement=new_name,
                            rule_id="deprecated_unittest_assertions",
                            description=f"self.{method_node.text} -> self.{new_name}",
                        )
                    )
                    applied_rules.add("deprecated_unittest_assertions")

        # ------------------------------------------------------------------
        # Rule 5: collections -> collections.abc imports
        # ------------------------------------------------------------------
        col_query = self.queries.get("collections_abc_import")
        col_spans_handled: Set[Tuple[int, int]] = set()
        if col_query:
            for env in col_query.captures(syntax_tree.root):
                imp_node = env.get("import_stmt")
                if not imp_node:
                    continue
                col_spans_handled.add((imp_node.start_byte, imp_node.end_byte))

        for stmt in ast.walk(tree):
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "collections" and stmt.level == 0:
                sb, eb = _span_from_ast(stmt, line_offsets, total_len)
                if col_spans_handled and (sb, eb) not in col_spans_handled:
                    continue
                abc_aliases = [a for a in stmt.names if a.name in COLLECTIONS_ABC_SYMBOLS]
                keep_aliases = [a for a in stmt.names if a.name not in COLLECTIONS_ABC_SYMBOLS]
                if not abc_aliases:
                    continue
                line_start = source_bytes.rfind(b"\n", 0, sb)
                indent = source_bytes[0 if line_start == -1 else line_start + 1 : sb].decode("utf-8", errors="replace")
                abc_str = ", ".join(f"{a.name} as {a.asname}" if a.asname else a.name for a in abc_aliases)
                lines_out: List[str] = []
                if keep_aliases:
                    keep_str = ", ".join(f"{a.name} as {a.asname}" if a.asname else a.name for a in keep_aliases)
                    lines_out.append(f"from collections import {keep_str}")
                    lines_out.append(f"{indent}from collections.abc import {abc_str}")
                else:
                    lines_out.append(f"from collections.abc import {abc_str}")
                patches.append(
                    BytePatch(
                        start_byte=sb,
                        end_byte=eb,
                        replacement="\n".join(lines_out),
                        rule_id="collections_abc_import",
                        description="Move ABC symbols from collections to collections.abc",
                    )
                )
                applied_rules.add("collections_abc_import")

        # ------------------------------------------------------------------
        # Rule 4: legacy typing imports -> PEP 585 & PEP 604
        # ------------------------------------------------------------------
        typing_imports: List[ast.ImportFrom] = []
        imported_legacy_names: Set[str] = set()
        typing_query = self.queries.get("legacy_typing_import")
        typing_spans: Set[Tuple[int, int]] = set()
        if typing_query:
            for env in typing_query.captures(syntax_tree.root):
                imp_node = env.get("import_stmt")
                if imp_node:
                    typing_spans.add((imp_node.start_byte, imp_node.end_byte))

        for stmt in ast.walk(tree):
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "typing" and stmt.level == 0:
                sb, eb = _span_from_ast(stmt, line_offsets, total_len)
                if not typing_spans or (sb, eb) in typing_spans:
                    typing_imports.append(stmt)
                    for a in stmt.names:
                        if a.name in LEGACY_TYPING_SYMBOLS and not a.asname:
                            imported_legacy_names.add(a.name)

        if imported_legacy_names:
            remaining_legacy: Set[str] = set()
            type_patches, replaced_names, leftover_names = self._rewrite_typing_annotations(
                tree=tree,
                source_bytes=source_bytes,
                line_offsets=line_offsets,
                imported_legacy=imported_legacy_names,
                has_future_annotations=has_future_ann,
            )
            patches.extend(type_patches)
            used_typing_legacy.update(replaced_names)
            remaining_legacy.update(leftover_names)
            if type_patches:
                applied_rules.add("legacy_typing_import")

            # Now clean up `from typing import ...` lines for symbols that are no longer needed
            removable = imported_legacy_names - remaining_legacy
            if removable:
                for stmt in typing_imports:
                    sb, eb = _span_from_ast(stmt, line_offsets, total_len)
                    kept = [a for a in stmt.names if a.asname or a.name not in removable]
                    if len(kept) == len(stmt.names):
                        continue
                    if kept:
                        kept_str = ", ".join(f"{a.name} as {a.asname}" if a.asname else a.name for a in kept)
                        patches.append(
                            BytePatch(
                                start_byte=sb,
                                end_byte=eb,
                                replacement=f"from typing import {kept_str}",
                                rule_id="legacy_typing_import",
                                description="Prune modernized PEP 585/604 typing imports",
                            )
                        )
                    else:
                        # Remove full line including trailing newline if safe
                        line_start = source_bytes.rfind(b"\n", 0, sb)
                        del_start = 0 if line_start == -1 else line_start + 1
                        del_end = eb
                        if del_end < total_len and source_bytes[del_end : del_end + 1] == b"\r":
                            del_end += 1
                        if del_end < total_len and source_bytes[del_end : del_end + 1] == b"\n":
                            del_end += 1
                        # Guard: if removing inside an `if TYPE_CHECKING:` body with single stmt, leave pass
                        prefix_slice = source_bytes[del_start:sb].decode("utf-8", errors="replace")
                        repl_str = f"{prefix_slice}pass\n" if prefix_slice.strip() == "" and len(prefix_slice) > 0 else ""
                        patches.append(
                            BytePatch(
                                start_byte=del_start,
                                end_byte=del_end,
                                replacement=repl_str,
                                rule_id="legacy_typing_import",
                                description="Remove obsolete typing import statement",
                            )
                        )
                    applied_rules.add("legacy_typing_import")

        # ------------------------------------------------------------------
        # Rule 7: @validator(...) -> @field_validator(...) + @classmethod
        # ------------------------------------------------------------------
        validator_query = self.queries.get("pydantic_v1_validator_decorator")
        validator_spans: Set[Tuple[int, int]] = set()
        if validator_query:
            for env in validator_query.captures(syntax_tree.root):
                dec_node = env.get("decorator_node")
                if dec_node:
                    validator_spans.add((dec_node.start_byte, dec_node.end_byte))

        processed_values_fns: Set[int] = set()
        for cls in ast.walk(tree):
            if not isinstance(cls, ast.ClassDef):
                continue
            is_pydantic_cls = cls.name in analyzer.all_known_models
            for item in cls.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                has_classmethod = any(
                    isinstance(d, ast.Name) and d.id == "classmethod" for d in item.decorator_list
                )
                added_cm_for_fn = False
                for dec in item.decorator_list:
                    if not isinstance(dec, ast.Call):
                        continue
                    dec_name = _attr_chain(dec.func) or ""
                    if dec_name not in ("validator", "pydantic.validator"):
                        continue
                    ds, de = _span_from_ast(dec, line_offsets, total_len)
                    at_pos = source_bytes.rfind(b"@", 0, ds + 1)
                    dec_start = at_pos if at_pos != -1 else ds
                    if not is_pydantic_cls:
                        skipped_fp.append(
                            f"pydantic_v1_validator_decorator@L{dec.lineno}: skipped non-BaseModel class `{cls.name}`"
                        )
                        continue

                    new_dec_src, uses_values, val_warnings = self._rewrite_validator_decorator(
                        dec=dec,
                        fn=item,
                        source_bytes=source_bytes,
                        line_offsets=line_offsets,
                        add_classmethod=not has_classmethod,
                    )
                    warnings.extend(val_warnings)

                    patches.append(
                        BytePatch(
                            start_byte=dec_start,
                            end_byte=de,
                            replacement=new_dec_src,
                            rule_id="pydantic_v1_validator_decorator",
                            description="@validator -> @field_validator",
                        )
                    )
                    if not has_classmethod and not added_cm_for_fn:
                        def_sb, _ = _span_from_ast(item, line_offsets, total_len)
                        def_line_start = source_bytes.rfind(b"\n", 0, def_sb)
                        def_indent_start = 0 if def_line_start == -1 else def_line_start + 1
                        def_indent = source_bytes[def_indent_start:def_sb].decode("utf-8", errors="replace")
                        patches.append(
                            BytePatch(
                                start_byte=def_sb,
                                end_byte=def_sb,
                                replacement=f"@classmethod\n{def_indent}",
                                rule_id="pydantic_v1_validator_decorator",
                                description="Insert required @classmethod for @field_validator",
                            )
                        )
                        added_cm_for_fn = True

                    if uses_values and id(item) not in processed_values_fns:
                        processed_values_fns.add(id(item))
                        val_patches = self._rewrite_validator_values_param(item, source_bytes, line_offsets, total_len)
                        patches.extend(val_patches)
                        pydantic_needed_imports.add("ValidationInfo")

                    pydantic_needed_imports.add("field_validator")
                    pydantic_remove_imports.add("validator")
                    applied_rules.add("pydantic_v1_validator_decorator")

        # ------------------------------------------------------------------
        # Rule 8: class Config -> model_config = ConfigDict(...)
        # ------------------------------------------------------------------
        config_query = self.queries.get("pydantic_v1_inner_config_class")
        config_spans: Set[Tuple[int, int]] = set()
        if config_query:
            for env in config_query.captures(syntax_tree.root):
                cfg_node = env.get("config_class")
                if cfg_node:
                    config_spans.add((cfg_node.start_byte, cfg_node.end_byte))

        for cls in ast.walk(tree):
            if not isinstance(cls, ast.ClassDef):
                continue
            for item in cls.body:
                if isinstance(item, ast.ClassDef) and item.name == "Config":
                    sb, eb = _span_from_ast(item, line_offsets, total_len)
                    if cls.name not in analyzer.all_known_models:
                        skipped_fp.append(
                            f"pydantic_v1_inner_config_class@L{item.lineno}: skipped non-BaseModel `{cls.name}.Config`"
                        )
                        continue
                    line_start = source_bytes.rfind(b"\n", 0, sb)
                    indent = source_bytes[0 if line_start == -1 else line_start + 1 : sb].decode("utf-8", errors="replace")
                    cfg_repl, cfg_warnings = self._rewrite_inner_config(item, indent, source_bytes, line_offsets, total_len)
                    warnings.extend(cfg_warnings)
                    patches.append(
                        BytePatch(
                            start_byte=sb,
                            end_byte=eb,
                            replacement=cfg_repl,
                            rule_id="pydantic_v1_inner_config_class",
                            description="class Config -> model_config = ConfigDict(...)",
                        )
                    )
                    pydantic_needed_imports.add("ConfigDict")
                    applied_rules.add("pydantic_v1_inner_config_class")

        # ------------------------------------------------------------------
        # Import Consolidation for Pydantic v2 symbols
        # ------------------------------------------------------------------
        if pydantic_needed_imports or pydantic_remove_imports:
            imp_patches = self._update_pydantic_imports(
                tree=tree,
                source_bytes=source_bytes,
                line_offsets=line_offsets,
                total_len=total_len,
                add_symbols=pydantic_needed_imports,
                remove_symbols=pydantic_remove_imports,
            )
            patches.extend(imp_patches)

        migrated = apply_byte_patches(source, patches)
        diff = "".join(
            difflib.unified_diff(
                source.splitlines(keepends=True),
                migrated.splitlines(keepends=True),
                fromfile=f"a/{file_path}",
                tofile=f"b/{file_path}",
            )
        )
        return FileMigrationResult(
            file_path=file_path,
            original_source=source,
            migrated_source=migrated,
            patches=patches,
            rules_applied=sorted(applied_rules),
            skipped_false_positives=skipped_fp,
            warnings=warnings,
            unified_diff=diff,
            discovered_pydantic_models=set(analyzer.local_pydantic_models),
        )

    def _rewrite_typing_annotations(
        self,
        tree: ast.Module,
        source_bytes: bytes,
        line_offsets: List[int],
        imported_legacy: Set[str],
        has_future_annotations: bool,
    ) -> Tuple[List[BytePatch], Set[str], Set[str]]:
        total_len = len(source_bytes)
        patches: List[BytePatch] = []
        replaced_names: Set[str] = set()
        leftover_names: Set[str] = set()

        # Collect annotation / type expression roots so nested subscripts are transformed once at top level
        visited_ranges: List[Tuple[int, int]] = []

        def _overlaps_visited(sb: int, eb: int) -> bool:
            return any(sb >= vs and eb <= ve for vs, ve in visited_ranges)

        def _contains_str_literal(expr: ast.AST) -> bool:
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    return True
            return False

        def _render_type_expr(expr: ast.AST, top_level: bool = False) -> Tuple[str, Set[str], bool]:
            """Returns (rendered_source, used_legacy_set, kept_any_legacy)."""
            sb, eb = _span_from_ast(expr, line_offsets, total_len)
            orig = source_bytes[sb:eb].decode("utf-8", errors="replace")

            if isinstance(expr, ast.Name) and expr.id in imported_legacy:
                if expr.id in PEP585_TYPE_MAP:
                    return PEP585_TYPE_MAP[expr.id], {expr.id}, False
                return orig, set(), True

            if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and expr.value.id in imported_legacy:
                sym = expr.value.id
                if sym in PEP585_TYPE_MAP:
                    py_type = PEP585_TYPE_MAP[sym]
                    sl = expr.slice
                    if isinstance(sl, ast.Tuple):
                        parts: List[str] = []
                        used: Set[str] = {sym}
                        kept = False
                        for elt in sl.elts:
                            r_elt, u_elt, k_elt = _render_type_expr(elt)
                            parts.append(r_elt)
                            used |= u_elt
                            kept = kept or k_elt
                        rendered = f"{py_type}[{', '.join(parts)}]" if parts else f"{py_type}[()]"
                        return rendered, used, kept
                    r_sl, u_sl, k_sl = _render_type_expr(sl)
                    return f"{py_type}[{r_sl}]", ({sym} | u_sl), k_sl

                if sym == "Optional":
                    if not has_future_annotations and _contains_str_literal(expr.slice):
                        # Avoid runtime TypeError `"Model" | None` when __future__ annotations isn't enabled
                        r_sl, u_sl, k_sl = _render_type_expr(expr.slice)
                        inner_clean = r_sl.strip("\"'")
                        if "|" in inner_clean or '"' not in r_sl:
                            return f'"{inner_clean} | None"', ({"Optional"} | u_sl), k_sl
                        return f'"{inner_clean} | None"', ({"Optional"} | u_sl), k_sl
                    r_sl, u_sl, k_sl = _render_type_expr(expr.slice)
                    if r_sl.endswith("| None") or " | None" in r_sl.split(" | "):
                        return r_sl, ({"Optional"} | u_sl), k_sl
                    return f"{r_sl} | None", ({"Optional"} | u_sl), k_sl

                if sym == "Union":
                    sl = expr.slice
                    elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
                    if not has_future_annotations and any(_contains_str_literal(e) for e in elts):
                        rendered_parts: List[str] = []
                        used_u: Set[str] = {"Union"}
                        kept_u = False
                        for e in elts:
                            re_s, ue_s, ke_s = _render_type_expr(e)
                            rendered_parts.append(re_s.strip("\"'"))
                            used_u |= ue_s
                            kept_u = kept_u or ke_s
                        return f'"{" | ".join(rendered_parts)}"', used_u, kept_u
                    rendered_parts = []
                    used_u = {"Union"}
                    kept_u = False
                    for e in elts:
                        re_s, ue_s, ke_s = _render_type_expr(e)
                        rendered_parts.append(re_s)
                        used_u |= ue_s
                        kept_u = kept_u or ke_s
                    return " | ".join(rendered_parts), used_u, kept_u

            # Recurse cleanly for nested non-legacy subscripts like Callable[[List[int]], Optional[str]]
            if isinstance(expr, ast.Subscript):
                val_r, val_u, val_k = _render_type_expr(expr.value)
                sl = expr.slice
                if isinstance(sl, ast.Tuple):
                    parts = []
                    used_s = set(val_u)
                    kept_s = val_k
                    for elt in sl.elts:
                        re_s, ue_s, ke_s = _render_type_expr(elt)
                        parts.append(re_s)
                        used_s |= ue_s
                        kept_s = kept_s or ke_s
                    return f"{val_r}[{', '.join(parts)}]", used_s, kept_s
                sl_r, sl_u, sl_k = _render_type_expr(sl)
                return f"{val_r}[{sl_r}]", (val_u | sl_u), (val_k or sl_k)

            if isinstance(expr, ast.List):
                parts = []
                used_l: Set[str] = set()
                kept_l = False
                for elt in expr.elts:
                    re_s, ue_s, ke_s = _render_type_expr(elt)
                    parts.append(re_s)
                    used_l |= ue_s
                    kept_l = kept_l or ke_s
                return f"[{', '.join(parts)}]", used_l, kept_l

            return orig, set(), False

        # Candidate type-annotation nodes in deterministic source order
        candidates: List[ast.AST] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.arg) and node.annotation is not None:
                candidates.append(node.annotation)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
                candidates.append(node.returns)
            elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
                candidates.append(node.annotation)
            elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.Subscript, ast.Name)):
                # Type alias like `UserMap = Dict[str, int]`
                candidates.append(node.value)

        # Sort outermost first (start ascending, span descending)
        cand_with_spans = [(_span_from_ast(c, line_offsets, total_len), c) for c in candidates]
        cand_with_spans.sort(key=lambda item: (item[0][0], -(item[0][1] - item[0][0])))

        for (sb, eb), cand in cand_with_spans:
            if sb >= eb or _overlaps_visited(sb, eb):
                continue
            orig = source_bytes[sb:eb].decode("utf-8", errors="replace")
            rendered, used_syms, _ = _render_type_expr(cand, top_level=True)
            if rendered != orig and used_syms:
                visited_ranges.append((sb, eb))
                patches.append(
                    BytePatch(
                        start_byte=sb,
                        end_byte=eb,
                        replacement=rendered,
                        rule_id="legacy_typing_import",
                        description=f"{orig} -> {rendered}",
                    )
                )
                replaced_names.update(used_syms)

        # Check if any legacy typing Name still appears outside `from typing import ...` and outside patched ranges
        import_ranges = [
            _span_from_ast(s, line_offsets, total_len)
            for s in ast.walk(tree)
            if isinstance(s, ast.ImportFrom) and s.module == "typing"
        ]
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in imported_legacy:
                ns, ne = _span_from_ast(node, line_offsets, total_len)
                if not _overlaps_visited(ns, ne) and not any(ns >= isb and ne <= ieb for isb, ieb in import_ranges):
                    leftover_names.add(node.id)

        return patches, replaced_names, leftover_names

    def _rewrite_validator_decorator(
        self,
        dec: ast.Call,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        source_bytes: bytes,
        line_offsets: List[int],
        add_classmethod: bool,
    ) -> Tuple[str, bool, List[str]]:
        total_len = len(source_bytes)
        warnings: List[str] = []
        args_src: List[str] = []
        for a in dec.args:
            sb, eb = _span_from_ast(a, line_offsets, total_len)
            args_src.append(source_bytes[sb:eb].decode("utf-8", errors="replace"))

        mode_val: Optional[str] = None
        kept_kws: List[str] = []
        for kw in dec.keywords:
            if kw.arg == "pre":
                if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    mode_val = '"before"'
                elif isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    mode_val = '"after"'
                else:
                    warnings.append(f"Dynamic `pre=` on @validator for `{fn.name}`; defaulted to mode='before'")
                    mode_val = '"before"'
            elif kw.arg in ("always", "each_item", "whole"):
                warnings.append(f"Removed deprecated Pydantic v1 kwarg `{kw.arg}` on `{fn.name}`")
            elif kw.arg is not None:
                sb, eb = _span_from_ast(kw.value, line_offsets, total_len)
                val_txt = source_bytes[sb:eb].decode("utf-8", errors="replace")
                kept_kws.append(f"{kw.arg}={val_txt}")

        if mode_val is not None:
            kept_kws.append(f"mode={mode_val}")

        all_parts = args_src + kept_kws
        new_dec = f"@field_validator({', '.join(all_parts)})"
        uses_values = any(arg.arg == "values" for arg in fn.args.args)
        return new_dec, uses_values, warnings

    def _rewrite_validator_values_param(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        source_bytes: bytes,
        line_offsets: List[int],
        total_len: int,
    ) -> List[BytePatch]:
        """Rewrites `values` parameter in Pydantic v1 validator to `info: ValidationInfo` and `info.data`."""
        patches: List[BytePatch] = []
        for arg in fn.args.args:
            if arg.arg == "values":
                sb, eb = _span_from_ast(arg, line_offsets, total_len)
                patches.append(
                    BytePatch(
                        start_byte=sb,
                        end_byte=eb,
                        replacement="info: ValidationInfo",
                        rule_id="pydantic_v1_validator_decorator",
                        description="values -> info: ValidationInfo",
                    )
                )
        for stmt in fn.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and sub.id == "values":
                    sb, eb = _span_from_ast(sub, line_offsets, total_len)
                    patches.append(
                        BytePatch(
                            start_byte=sb,
                            end_byte=eb,
                            replacement="info.data",
                            rule_id="pydantic_v1_validator_decorator",
                            description="values -> info.data",
                        )
                    )
        return patches

    def _rewrite_inner_config(
        self,
        cfg_cls: ast.ClassDef,
        indent: str,
        source_bytes: bytes,
        line_offsets: List[int],
        total_len: int,
    ) -> Tuple[str, List[str]]:
        entries: List[str] = []
        warnings: List[str] = []
        for stmt in cfg_cls.body:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                key = stmt.targets[0].id
                vs, ve = _span_from_ast(stmt.value, line_offsets, total_len)
                val_txt = source_bytes[vs:ve].decode("utf-8", errors="replace")
                if key == "allow_mutation":
                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                        entries.append(f"frozen={not stmt.value.value}")
                    else:
                        entries.append(f"frozen=not ({val_txt})")
                elif key in PYDANTIC_CONFIG_KEY_MAP:
                    entries.append(f"{PYDANTIC_CONFIG_KEY_MAP[key]}={val_txt}")
                else:
                    warnings.append(f"Unmapped Pydantic Config option `{key}`; preserved verbatim in ConfigDict")
                    entries.append(f"{key}={val_txt}")
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                # Docstring inside Config class
                continue
            else:
                warnings.append("Non-assignment statement inside class Config omitted during ConfigDict conversion")

        if not entries:
            return f"model_config = ConfigDict()", warnings
        if len(entries) <= 2 and sum(len(e) for e in entries) <= 60:
            return f"model_config = ConfigDict({', '.join(entries)})", warnings
        inner_indent = indent + "    "
        joined = f",\n{inner_indent}".join(entries)
        return f"model_config = ConfigDict(\n{inner_indent}{joined},\n{indent})", warnings

    def _update_pydantic_imports(
        self,
        tree: ast.Module,
        source_bytes: bytes,
        line_offsets: List[int],
        total_len: int,
        add_symbols: Set[str],
        remove_symbols: Set[str],
    ) -> List[BytePatch]:
        pyd_stmts = [
            stmt
            for stmt in tree.body
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "pydantic" and stmt.level == 0
        ]
        if pyd_stmts:
            patches: List[BytePatch] = []
            added_done = False
            for stmt in pyd_stmts:
                sb, eb = _span_from_ast(stmt, line_offsets, total_len)
                existing = [a for a in stmt.names if a.name not in remove_symbols]
                existing_names = {a.name for a in existing}
                to_add = sorted(s for s in add_symbols if s not in existing_names) if not added_done else []
                added_done = True
                all_parts = [f"{a.name} as {a.asname}" if a.asname else a.name for a in existing] + to_add
                if not all_parts:
                    line_start = source_bytes.rfind(b"\n", 0, sb)
                    del_start = 0 if line_start == -1 else line_start + 1
                    del_end = eb
                    if del_end < total_len and source_bytes[del_end : del_end + 1] == b"\r":
                        del_end += 1
                    if del_end < total_len and source_bytes[del_end : del_end + 1] == b"\n":
                        del_end += 1
                    patches.append(
                        BytePatch(
                            start_byte=del_start,
                            end_byte=del_end,
                            replacement="",
                            rule_id="pydantic_import_sync",
                            description="Remove obsolete Pydantic v1 import",
                        )
                    )
                else:
                    patches.append(
                        BytePatch(
                            start_byte=sb,
                            end_byte=eb,
                            replacement=f"from pydantic import {', '.join(all_parts)}",
                            rule_id="pydantic_import_sync",
                            description="Synchronize Pydantic v2 imports",
                        )
                    )
            return patches
        # Fallback: insert after last top-level import
        insert_pos = 0
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                _, eb = _span_from_ast(stmt, line_offsets, total_len)
                nl = source_bytes.find(b"\n", eb)
                insert_pos = (nl + 1) if nl != -1 else eb
        sorted_add = sorted(add_symbols)
        return [
            BytePatch(
                start_byte=insert_pos,
                end_byte=insert_pos,
                replacement=f"from pydantic import {', '.join(sorted_add)}\n",
                rule_id="pydantic_import_sync",
                description="Insert Pydantic v2 imports",
            )
        ]
