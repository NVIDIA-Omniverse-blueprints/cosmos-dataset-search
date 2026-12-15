# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile CVDS structured and Milvus-style boolean filters to Lance SQL.

The parser accepts comparison/boolean/list/LIKE expressions, zero-based array
access, and JSON_CONTAINS / ARRAY_CONTAINS with scalar values (including the
ALL/ANY variants with up to 256 scalar operands). Nested JSON object access is
supported with dots or quoted brackets. It never evaluates Python or passes
user SQL through to the database; other Milvus functions and SQL are rejected.
"""

import ast
import json
import math
import re
from typing import Any

import pyarrow as pa

from src.haystack.components.lancedb.numeric_json_indexes import (
    indexed_numeric_column,
    is_numeric_index_column,
)
from src.visual_search.exceptions import InputValidationError

_TOKEN = re.compile(
    r"\s*(?:(?P<string>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
    r"|(?P<number>-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<operator>==|!=|>=|<=|&&|\|\||[><=])"
    r"|(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)|(?P<punct>[().,\[\]]))"
)
_CONTAINS = {
    prefix + suffix
    for prefix in ("json_contains", "array_contains")
    for suffix in ("", "_all", "_any")
}


def sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, int) and value == -(2**63):
        # The native parser first reads the positive magnitude of a negative
        # literal. INT64_MIN's magnitude overflows INT64 and becomes Float64;
        # an explicit constant cast preserves the exact signed boundary.
        return "CAST('-9223372036854775808' AS BIGINT)"
    if isinstance(value, (int, float)) and math.isfinite(value):
        return str(value)
    raise InputValidationError("Filter values must be finite scalars or scalar lists.")


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _jsonpath_literal(value: Any) -> str:
    if not isinstance(value, float):
        return json.dumps(value)
    # Pinned jsonb 0.5.6 tries integer parsers before its float parser, so
    # "1.5" is consumed as "1" and leaves invalid syntax. Leading-dot
    # scientific notation reaches the native float parser without changing
    # the value or coercing string/boolean array elements into numbers.
    # https://github.com/databendlabs/jsonb/blob/v0.5.6/src/jsonpath/parser.rs
    mantissa, _, exponent = repr(abs(value)).partition("e")
    whole, _, fraction = mantissa.partition(".")
    sign = "-" if value < 0 else ""
    return f"{sign}.{whole}{fraction}e{int(exponent or 0) + len(whole)}"


class _Parser:
    def __init__(self, expression: str):
        self.tokens = []
        position = 0
        expression = expression.strip()
        while position < len(expression):
            match = _TOKEN.match(expression, position)
            if not match:
                raise InputValidationError(
                    f"Unsupported filter syntax at character {position}."
                )
            self.tokens.append((match.lastgroup, match.group(match.lastgroup)))
            position = match.end()
        self.position = 0

    def peek(self, *values):
        return (
            self.position < len(self.tokens)
            and self.tokens[self.position][1].lower() in values
        )

    def take(self):
        if self.position >= len(self.tokens):
            raise InputValidationError("Incomplete filter expression.")
        token = self.tokens[self.position]
        self.position += 1
        return token

    def require(self, value):
        if not self.peek(value):
            raise InputValidationError(f"Expected {value!r} in filter expression.")
        self.take()

    def parse(self):
        result = self.logical_or()
        if self.position != len(self.tokens):
            raise InputValidationError("Unexpected token after filter expression.")
        return result

    def logical_or(self):
        terms = [self.logical_and()]
        while self.peek("or", "||"):
            self.take()
            terms.append(self.logical_and())
        return terms[0] if len(terms) == 1 else {"operator": "OR", "conditions": terms}

    def logical_and(self):
        terms = [self.term()]
        while self.peek("and", "&&"):
            self.take()
            terms.append(self.term())
        return terms[0] if len(terms) == 1 else {"operator": "AND", "conditions": terms}

    def term(self):
        if self.peek("not"):
            self.take()
            return {"operator": "NOT", "conditions": [self.term()]}
        if self.peek("("):
            self.take()
            result = self.logical_or()
            self.require(")")
            return result
        if self.peek(*_CONTAINS):
            function = self.take()[1].lower()
            self.require("(")
            field = self.field()
            self.require(",")
            value = self.value()
            self.require(")")
            return {"field": field, "operator": function, "value": value}
        parts = self.field()
        operator = self.take()[1].lower()
        if operator == "not":
            operator += " " + self.take()[1].lower()
        if operator == "is":
            negate = self.peek("not")
            if negate:
                self.take()
            self.require("null")
            return {
                "field": parts,
                "operator": "!=" if negate else "==",
                "value": None,
            }
        return {"field": parts, "operator": operator, "value": self.value()}

    def field(self):
        kind, field = self.take()
        if kind != "name":
            raise InputValidationError("A filter comparison must begin with a field.")
        parts = [field]
        while self.peek(".", "["):
            if self.take()[1] == ".":
                kind, part = self.take()
                if kind != "name":
                    raise InputValidationError("Invalid dotted field name.")
                parts.append(part)
            else:
                part = self.value()
                if type(part) not in (str, int) or (isinstance(part, int) and part < 0):
                    raise InputValidationError("Invalid JSON field or array index.")
                parts.append(part)
                self.require("]")
        return parts

    def value(self):
        kind, raw = self.take()
        if kind == "string":
            try:
                return ast.literal_eval(raw)
            except (SyntaxError, ValueError) as exc:
                raise InputValidationError("Invalid quoted filter value.") from exc
        if kind == "number":
            return float(raw) if any(c in raw for c in ".eE") else int(raw)
        if raw.lower() in ("true", "false", "null", "none"):
            return {"true": True, "false": False, "null": None, "none": None}[
                raw.lower()
            ]
        if raw == "[":
            values = []
            while not self.peek("]"):
                values.append(self.value())
                if not self.peek(","):
                    break
                self.take()
            self.require("]")
            return values
        raise InputValidationError("Filter values must be quoted strings or literals.")


def _json_type(field: pa.Field) -> bool:
    return (
        isinstance(field.type, pa.JsonType)
        or (field.metadata or {}).get(b"ARROW:extension:name") == b"lance.json"
    )


def compile_filter(
    filters: Any,
    schema: pa.Schema,
    meta_column="_cvds_meta",
    *,
    numeric_index_candidates=None,
    complete_numeric_indexes=frozenset(),
) -> str:
    """Compile a filter, optionally collecting referenced numeric candidate columns.

    A caller may supply complete_numeric_indexes only after proving no NULLs
    in those columns on the exact pinned snapshot used for the query. Other
    callers retain the original JSON predicate as a necessary residual check.
    """
    if not filters:
        return "TRUE"
    raw_expression = isinstance(filters, str)
    if raw_expression:
        filters = _Parser(filters).parse()
    if not isinstance(filters, dict):
        raise InputValidationError("Filters must be an object or a boolean expression.")

    def resolve_field(field):
        if not isinstance(field, (str, list)):
            raise InputValidationError("Filter field must be a field name.")
        if isinstance(field, str):
            parser = _Parser(field)
            parts = parser.field()
            if parser.position != len(parser.tokens):
                raise InputValidationError("Invalid filter field path.")
        else:
            parts = list(field)
        if (
            not parts
            or not isinstance(parts[0], str)
            or any(
                type(part) not in (str, int)
                or (isinstance(part, str) and not part)
                or (isinstance(part, int) and part < 0)
                for part in parts
            )
        ):
            raise InputValidationError("Filter field cannot be empty.")
        if parts[0] == "meta":
            parts = parts[1:]
        if not parts or any(not str(part) for part in parts):
            raise InputValidationError("Filter field cannot be empty.")
        if is_numeric_index_column(parts[0]):
            raise InputValidationError(
                "Internal numeric index columns are not public filter fields."
            )
        if parts[0] in schema.names and parts[0] != meta_column:
            column = schema.field(parts[0])
            if len(parts) > 1 and not (
                _json_type(column) or pa.types.is_list(column.type)
            ):
                raise InputValidationError("Nested access requires a JSON field.")
            return quote_identifier(parts[0]), parts[1:], column
        return quote_identifier(meta_column), parts, schema.field(meta_column)

    def json_path(parts):
        return "$" + "".join(
            f"[{part}]" if isinstance(part, int) else "." + json.dumps(part)
            for part in parts
        )

    def json_numeric_filter(field, operator, value):
        source, parts, column = resolve_field(field)
        if not _json_type(column):
            return None
        path = json_path(parts)
        raw = f"json_extract({source}, {sql_literal(path)})"
        projected = (
            indexed_numeric_column(schema, parts[0])
            if source == quote_identifier(meta_column)
            and len(parts) == 1
            and isinstance(parts[0], str)
            else None
        )
        integer_row = f"COALESCE(regexp_like({raw}, '^-?[0-9]+$'), FALSE)"
        number_row = f"COALESCE(regexp_like({raw}, '^-?[0-9]'), FALSE)"
        comparison_op = "==" if operator in ("=", "!=", "in", "not in") else operator
        values = value if isinstance(value, list) else [value]

        def typed_comparison(item, integer):
            sql_literal(item)  # Validate finite scalar before floor/ceil/casts.
            op = comparison_op
            if integer:
                threshold = item
                if isinstance(item, float):
                    if op == "==" and not item.is_integer():
                        return "FALSE"
                    threshold = (
                        math.ceil(item) if op in ("<", ">=") else math.floor(item)
                    )
                # JSONB stores at most 64-bit integers. DECIMAL preserves all
                # of them, and avoids DOUBLE rounding nanosecond timestamps.
                if abs(threshold) >= 10**38:
                    matches = (op in ("<", "<=") and threshold > 0) or (
                        op in (">", ">=") and threshold < 0
                    )
                    return "TRUE" if matches else "FALSE"
                expression = f"TRY_CAST({raw} AS DECIMAL(38, 0))"
                literal = f"CAST({sql_literal(str(threshold))} AS DECIMAL(38, 0))"
            else:
                threshold = float(item)
                if isinstance(item, int) and threshold != item:
                    if op == "==":
                        return "FALSE"
                    # A nonrepresentable integer lies between two doubles.
                    # Compare against the correctly inclusive nearest boundary.
                    if op in ("<", "<="):
                        op = "<=" if threshold < item else "<"
                    else:
                        op = ">" if threshold < item else ">="
                expression = f"TRY_CAST({raw} AS DOUBLE)"
                literal = sql_literal(threshold)
            return f"{expression} {'=' if op == '==' else op} {literal}"

        terms = []
        for item in values:
            sql_literal(item)  # Reject non-finite values before choosing a path.
            if -(2**53) < item < 2**53:
                # Integers around this threshold are exactly representable as
                # DOUBLE. Integers outside that range cannot round across it.
                # Raw JSON strings retain their quotes, so TRY_CAST rejects
                # strings/bools/objects instead of coercing their types. Keep
                # the precise integer/float path below at and beyond +/-2**53.
                # IS TRUE maps NULL to false without the duplicate extraction
                # produced by the native optimizer for COALESCE(expr, FALSE).
                op = "=" if comparison_op == "==" else comparison_op
                term = (
                    f"((TRY_CAST({raw} AS DOUBLE) {op} "
                    f"{sql_literal(float(item))}) IS TRUE)"
                )
                if projected:
                    if numeric_index_candidates is not None:
                        numeric_index_candidates.add(projected)
                    column_name = quote_identifier(projected)
                    if projected in complete_numeric_indexes:
                        terms.append(f"({column_name} {op} {sql_literal(float(item))})")
                        continue
                    # The index is only a necessary condition; original JSON
                    # remains authoritative. NULL includes missing/mixed types
                    # and rows from older full-row writers that lack derived
                    # values. Their exact predicate is evaluated as residual.
                    candidate = (
                        f"({column_name} {op} {sql_literal(float(item))} "
                        f"OR {column_name} IS NULL)"
                    )
                    term = f"({candidate} AND {term})"
                terms.append(term)
                continue
            integer = typed_comparison(item, True)
            floating = typed_comparison(item, False)
            terms.append(
                f"(({integer_row} AND ({integer})) OR "
                f"({number_row} AND NOT ({integer_row}) AND ({floating})))"
            )
        # Keep long membership expressions balanced rather than deeply nested.
        while len(terms) > 1:
            terms = [
                (
                    "(" + terms[i] + " OR " + terms[i + 1] + ")"
                    if i + 1 < len(terms)
                    else terms[i]
                )
                for i in range(0, len(terms), 2)
            ]
        # Milvus != / NOT IN include missing and differently typed values.
        result = terms[0]
        return f"NOT {result}" if operator in ("!=", "not in") else result

    def validate_array_value(dtype, value):
        valid = (
            (pa.types.is_string(dtype) and isinstance(value, str))
            or (pa.types.is_boolean(dtype) and isinstance(value, bool))
            or (
                (pa.types.is_integer(dtype) or pa.types.is_floating(dtype))
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            )
        )
        if not valid:
            raise InputValidationError(
                "Filter value does not match ARRAY element type."
            )

    def field_expression(field, value):
        source, parts, column = resolve_field(field)
        if not parts:
            return source, None, False
        if pa.types.is_list(column.type):
            if len(parts) != 1 or not isinstance(parts[0], int):
                raise InputValidationError("ARRAY access requires one integer index.")
            if value is not None:
                validate_array_value(column.type.value_type, value)
            # Milvus arrays are zero-based; DataFusion array_element is one-based.
            return f"array_element({source}, {parts[0] + 1})", None, False
        path = json_path(parts)
        raw = f"json_extract({source}, {sql_literal(path)})"
        if isinstance(value, str):
            return raw, f"{raw} LIKE '\"%'", True
        if isinstance(value, bool):
            return f"TRY_CAST({raw} AS BOOLEAN)", f"{raw} IN ('true', 'false')", False
        if isinstance(value, (int, float)):
            return f"TRY_CAST({raw} AS DOUBLE)", None, False
        # Typed json_get_* UDFs raise on incompatible objects/scalars in the
        # pinned runtime, even with an AND guard. TRY_CAST over raw JSON is safe.
        return f"NULLIF({raw}, 'null')", None, False

    def comparison_literal(value, json_string=False):
        if not json_string:
            return sql_literal(value)
        return sql_literal(json.dumps(value, ensure_ascii=False))

    def json_like_pattern(value):
        # A JSON escape encodes one character. '_' must consume that entire
        # escape, not one byte of e.g. '\\n' or '\\"'. The regex only comes from
        # escaped literals and these fixed wildcard fragments.
        character = r'(?:[^"\\]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))'
        result = ['^"']
        position = 0
        while position < len(value):
            char = value[position]
            position += 1
            if char in "%_":
                result.append(character + ("*" if char == "%" else ""))
                continue
            if char == "\\" and position < len(value):
                char = value[position]
                position += 1
            encoded = json.dumps(char, ensure_ascii=False)[1:-1]
            result.append(re.escape(encoded))
        result.append('"$')
        return sql_literal("".join(result))

    def contains(field, operator, value):
        multiple = operator.endswith(("_all", "_any"))
        if multiple and not isinstance(value, list):
            raise InputValidationError("CONTAINS_ALL/ANY requires a scalar list.")
        values = value if multiple else [value]
        if not values or len(values) > 256:
            raise InputValidationError("CONTAINS requires 1 to 256 scalar operands.")
        for item in values:
            if item is None:
                raise InputValidationError("CONTAINS does not support null operands.")
            sql_literal(item)  # Reject objects, nested lists and non-finite values.
        source, parts, column = resolve_field(field)
        if pa.types.is_list(column.type) and not parts:
            for item in values:
                validate_array_value(column.type.value_type, item)
            if multiple:
                function = (
                    "array_has_all" if operator.endswith("_all") else "array_has_any"
                )
                literal = "[" + ",".join(sql_literal(item) for item in values) + "]"
                return f"{function}({source}, {literal})"
            return f"array_has({source}, {sql_literal(value)})"
        if not _json_type(column):
            raise InputValidationError("CONTAINS requires an ARRAY or JSON field.")
        path = json_path(parts)
        # json_array_contains coerces 1 and "1" to the same match. JSONPath
        # comparisons preserve Milvus's number/string/boolean distinctions.
        conditions = []
        for item in values:
            matching = path + "[*] ? (@ == " + _jsonpath_literal(item) + ")"
            # JSONPath comparisons also unwrap a nested array. Compare the
            # matching sequence with its array-only subsequence: they differ
            # exactly when a direct scalar matched. Array-index existence is
            # strict in jsonb, unlike its wildcard/comparison unwrapping.
            nested = matching + " ? (exists(@[0]))"
            conditions.append(
                f"COALESCE(json_extract({source}, {sql_literal(matching)}), 'null')"
                f" <> COALESCE(json_extract({source}, {sql_literal(nested)}), 'null')"
            )
        join = " OR " if operator.endswith("_any") else " AND "
        array_guard = f"json_extract({source}, {sql_literal(path)}) LIKE '[%'"
        return "(" + array_guard + " AND (" + join.join(conditions) + "))"

    def comparison(node):
        if not all(key in node for key in ("field", "operator", "value")):
            raise InputValidationError(
                "Filter comparison requires field/operator/value."
            )
        if not isinstance(node["operator"], str):
            raise InputValidationError("Filter operator must be a string.")
        operator = node["operator"].lower()
        value = node["value"]
        if operator in _CONTAINS:
            return contains(node["field"], operator, value)
        if operator in ("in", "not in"):
            if not isinstance(value, list):
                raise InputValidationError("IN filters require a list.")
            if not value:
                resolve_field(node["field"])
                return "FALSE" if operator == "in" else "TRUE"
            if all(type(item) in (int, float) for item in value):
                numeric = json_numeric_filter(node["field"], operator, value)
                if numeric is not None:
                    return numeric
            # Identity filters can contain thousands of clip IDs. Keep them as
            # one native IN node instead of a deeply nested OR expression.
            if all(type(item) is type(value[0]) and item is not None for item in value):
                expr, guard, json_string = field_expression(node["field"], value[0])
                membership = f"{expr} IN ({','.join(comparison_literal(item, json_string) for item in value)})"
                if guard:
                    membership = f"COALESCE(({guard}) AND ({membership}), FALSE)"
                membership = f"({membership})"
                return (
                    membership
                    if operator == "in"
                    else f"NOT COALESCE({membership}, FALSE)"
                )
            conditions = [
                comparison({"field": node["field"], "operator": "==", "value": v})
                for v in value
            ]
            membership = "(" + " OR ".join(conditions) + ")"
            return membership if operator == "in" else f"NOT {membership}"
        if operator not in ("=", "==", "!=", ">", ">=", "<", "<=", "like", "not like"):
            raise InputValidationError(f"Unsupported filter operator {operator!r}.")
        if operator in ("!=", "not like"):
            _, _, column = resolve_field(node["field"])
            if _json_type(column):
                # Milvus negates the complete typed match: missing, null and
                # differently typed JSON values all satisfy an exclusion.
                # SQL NULL and a type guard around != would drop those rows.
                positive = comparison(
                    {
                        **node,
                        "operator": "==" if operator == "!=" else "like",
                    }
                )
                return f"NOT COALESCE({positive}, FALSE)"
        if type(value) in (int, float) and "like" not in operator:
            numeric = json_numeric_filter(node["field"], operator, value)
            if numeric is not None:
                return numeric
        expr, guard, json_string = field_expression(node["field"], value)
        if value is None:
            if operator not in ("=", "==", "!="):
                raise InputValidationError("NULL only supports equality comparisons.")
            return f"({expr} IS {'NOT ' if operator == '!=' else ''}NULL)"
        if "like" in operator and not isinstance(value, str):
            raise InputValidationError("LIKE requires a string pattern.")
        sql_operator = "=" if operator in ("=", "==") else operator.upper()
        literal = comparison_literal(value, json_string)
        result = f"{expr} {sql_operator} {literal}"
        if json_string and operator in (">", ">=", "<", "<="):
            source, parts, _ = resolve_field(node["field"])
            predicate = (
                json_path(parts) + " ? (@ " + operator + " " + json.dumps(value) + ")"
            )
            result = f"json_exists({source}, {sql_literal(predicate)})"
        if json_string and "like" in operator:
            result = f"regexp_like({expr}, {json_like_pattern(value)})"
            if operator == "not like":
                result = f"NOT ({result})"
        elif "like" in operator:
            result += " ESCAPE '\\'"
        if guard:
            result = f"COALESCE(({guard}) AND ({result}), FALSE)"
        return f"({result})"

    def visit(node, negate=False):
        if not isinstance(node, dict):
            raise InputValidationError("Filter conditions must be objects.")
        if "conditions" not in node:
            if negate:
                # The CVDS structured Milvus converter inverts comparisons
                # before execution. In particular, NOT(n > 1) becomes n <= 1,
                # excluding missing/wrongly typed JSON values. Raw Milvus NOT
                # instead negates their non-match and includes them.
                inverse = {
                    "=": "!=",
                    "==": "!=",
                    "!=": "==",
                    ">": "<=",
                    ">=": "<",
                    "<": ">=",
                    "<=": ">",
                    "in": "not in",
                    "not in": "in",
                    "like": "not like",
                    "not like": "like",
                }.get(str(node.get("operator", "")).lower())
                if inverse is not None:
                    return comparison({**node, "operator": inverse})
                return f"NOT ({comparison(node)})"
            return comparison(node)
        if not isinstance(node.get("operator", "AND"), str):
            raise InputValidationError("Logical operator must be a string.")
        operator = node.get("operator", "AND").upper()
        if operator not in ("AND", "OR", "NOT"):
            raise InputValidationError(f"Unsupported logical operator {operator!r}.")
        conditions = node["conditions"]
        if not isinstance(conditions, list) or not conditions:
            raise InputValidationError("Logical filters require non-empty conditions.")
        if not raw_expression:
            if operator == "NOT":
                operator = "AND"
                negate = not negate
            if negate:
                operator = "OR" if operator == "AND" else "AND"
            join = " OR " if operator == "OR" else " AND "
            return "(" + join.join(visit(item, negate) for item in conditions) + ")"
        join = " OR " if operator == "OR" else " AND "
        result = "(" + join.join(visit(item) for item in conditions) + ")"
        if operator == "NOT":
            return f"NOT COALESCE({result}, FALSE)"
        return result

    return visit(filters)
