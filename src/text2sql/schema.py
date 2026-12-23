"""Đọc schema thành dữ liệu có cấu trúc, và (tách riêng) in ra chữ cho prompt.

`read_schema` cần file database. `render_schema` và `fit_schema` chỉ cần file JSON đã lưu,
nên đổi cách in không phải đọc lại database.
"""

import csv
import io
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from text2sql.executor import connect_read_only

Count = Callable[[str], int]
Key = tuple[str, str]


class Column(BaseModel):
    name: str
    type: str
    primary_key: bool = False
    references: list[str] | None = None  # [bảng, cột]
    full_name: str = ""
    description: str = ""
    value_description: str = ""
    examples: list[int | float | str] = []


class Table(BaseModel):
    name: str
    columns: list[Column]


class Schema(BaseModel):
    db_id: str
    tables: list[Table]
    full_tokens: int | None = None


# --- Đọc từ database ---------------------------------------------------------


def quote_name(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def decode_csv(data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    return text.replace("\x00", "")


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def read_descriptions(folder: Path) -> dict[str, dict[str, dict[str, str]]]:
    """{tên bảng: {tên cột: {trường: chữ}}}, tên viết thường."""
    tables = {}
    for file in sorted(folder.glob("*.csv")):
        columns = {}
        for raw in csv.DictReader(io.StringIO(decode_csv(file.read_bytes()), newline="")):
            row = {_clean(k).lower(): _clean(v) for k, v in raw.items() if isinstance(k, str)}
            name = row.get("original_column_name", "").lower()
            if name:
                columns.setdefault(name, row)
        tables[file.stem.strip().lower()] = columns
    return tables


def _examples(conn, table: str, column: str, count: int, chars: int, scan_rows: int) -> list:
    name = quote_name(column)
    # Không sắp xếp hay lấy ngẫu nhiên: cùng một file luôn cho cùng giá trị.
    rows = conn.execute(
        f"SELECT DISTINCT v FROM (SELECT {name} AS v FROM {quote_name(table)} LIMIT ?) "
        "WHERE v IS NOT NULL AND typeof(v) <> 'blob' AND trim(v) <> '' LIMIT ?",
        (scan_rows, count * 5),
    )
    found: list = []
    for (value,) in rows:
        if isinstance(value, float) and value in (float("inf"), float("-inf")):
            continue
        short = _clean(value)[:chars] if isinstance(value, str) else value
        if short != "" and short not in found:
            found.append(short)
    return found[:count]


def read_schema(
    db_id: str,
    db_path: Path,
    description_dir: Path,
    *,
    example_values: int = 3,
    example_chars: int = 50,
    scan_rows: int = 100_000,
) -> Schema:
    descriptions = read_descriptions(description_dir)
    conn = connect_read_only(db_path)
    try:
        names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY rowid"
            )
        ]
        info = {n: conn.execute(f"PRAGMA table_info({quote_name(n)})").fetchall() for n in names}
        real_name = {n.lower(): n for n in names}
        tables = []
        for name in names:
            links: dict[str, list[str]] = {}
            for fk in conn.execute(f"PRAGMA foreign_key_list({quote_name(name)})"):
                _, seq, parent, source, target = fk[:5]
                parent = real_name.get(parent.lower(), parent)
                if target is None:  # Trỏ tới khóa chính của bảng cha
                    keys = sorted((r[5], r[1]) for r in info.get(parent, []) if r[5])
                    target = keys[seq][1] if seq < len(keys) else ""
                links.setdefault(source.lower(), [parent, target])
            notes = descriptions.get(name.lower(), {})
            columns = []
            for _, column, kind, _, _, pk in info[name]:
                note = notes.get(_clean(column).lower(), {})
                columns.append(
                    Column(
                        name=column,
                        type=kind.upper(),
                        primary_key=bool(pk),
                        references=links.get(column.lower()),
                        full_name=note.get("column_name", ""),
                        description=note.get("column_description", ""),
                        value_description=note.get("value_description", ""),
                        examples=_examples(
                            conn, name, column, example_values, example_chars, scan_rows
                        ),
                    )
                )
            tables.append(Table(name=name, columns=columns))
        return Schema(db_id=db_id, tables=tables)
    finally:
        conn.close()


# --- In ra chữ ---------------------------------------------------------------

RESERVED = set(
    "add all alter and as asc between by case check column commit create cross default delete "
    "desc distinct drop else end except exists foreign from full group having in index inner "
    "insert intersect into is join key left like limit natural not null offset on or order "
    "outer primary references right rollback select set table then to transaction union unique "
    "update using values view when where with".split()
)


@dataclass(frozen=True)
class RenderOptions:
    description_chars: int | None = None
    max_examples: int = 3
    no_detail: frozenset[Key] = frozenset()
    dropped: frozenset[Key] = frozenset()


def display_name(name: str) -> str:
    plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and name.lower() not in RESERVED
    return name if plain else quote_name(name)


def _words_only(text: str) -> str:
    return re.sub(r"\W|_", "", text).lower()


def describe(column: Column) -> str:
    """Ghép mô tả, bỏ phần chỉ lặp lại tên cột."""
    seen, parts = {_words_only(column.name), ""}, []
    for text in (column.full_name, column.description, column.value_description):
        if _words_only(text) not in seen:
            seen.add(_words_only(text))
            parts.append(text)
    return "; ".join(parts)


def _literal(value: int | float | str) -> str:
    return "'" + value.replace("'", "''") + "'" if isinstance(value, str) else str(value)


def _column_line(table: str, column: Column, options: RenderOptions) -> str:
    parts = [f"{display_name(column.name)} {column.type}".rstrip()]
    if column.primary_key:
        parts.append("primary key")
    if column.references:
        target = ".".join(display_name(n) for n in column.references if n)
        parts.append(f"references {target}")
    if (table, column.name) not in options.no_detail:
        text = describe(column)
        limit = options.description_chars
        if limit is not None and len(text) > limit:
            text = text[:limit].rstrip()
        if text:
            parts.append(text)
        if column.examples and options.max_examples:
            shown = ", ".join(_literal(v) for v in column.examples[: options.max_examples])
            parts.append(f"examples: {shown}")
    return "  " + ", ".join(parts)


def schema_lines(schema: Schema, options: RenderOptions) -> list[str]:
    lines = []
    for table in schema.tables:
        lines.append(f"Table {display_name(table.name)}")
        lines += [
            _column_line(table.name, c, options)
            for c in table.columns
            if (table.name, c.name) not in options.dropped
        ]
    return lines


def compact_lines(schema: Schema) -> list[str]:
    """Mỗi bảng một dòng, chỉ có tên cột. Dùng khi in đầy đủ thì phải bỏ bớt cột."""
    return [
        f"Table {display_name(t.name)}: " + ", ".join(display_name(c.name) for c in t.columns)
        for t in schema.tables
    ]


def render_schema(schema: Schema, options: RenderOptions | None = None) -> str:
    return "\n".join(schema_lines(schema, options or RenderOptions()))


# --- Rút gọn cho vừa budget --------------------------------------------------

STOP_WORDS = set(
    "a an and are as at be by for from give had has have how in is it its list many much of on "
    "or please refer refers state that the their them there these they this to was were what "
    "when where which who whose with".split()
)


def words(text: str) -> set[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    found = re.findall(r"[a-z]+|\d+", text.lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found} - STOP_WORDS


def score_columns(schema: Schema, question: str, evidence: str) -> dict[Key, float]:
    """Điểm liên quan của từng cột. Chỉ dùng câu hỏi và evidence, không bao giờ dùng SQL chuẩn."""
    text = f"{question}\n{evidence}"
    asked, compact = words(text), " ".join(text.lower().split())
    scores = {}
    for table in schema.tables:
        in_table = len(words(table.name) & asked)
        for column in table.columns:
            score = 3.0 * len(words(f"{column.name} {column.full_name}") & asked)
            score += len(words(f"{column.description} {column.value_description}") & asked)
            score += 0.5 * in_table
            pattern = rf"(?<!\w){re.escape(column.name.lower())}(?!\w)"
            if re.search(pattern, compact):
                score += 10  # Tên cột xuất hiện nguyên văn
            for value in column.examples:
                if isinstance(value, str) and len(value) > 2 and value.lower() in compact:
                    score += 2
            scores[table.name, column.name] = score
    return scores


def keep_details(schema: Schema, descriptions: bool, examples: bool) -> Schema:
    """Bản sao của schema, bỏ mô tả hoặc giá trị mẫu. Tên, kiểu và khóa luôn còn."""
    removed: dict = {}
    if not descriptions:
        removed |= {"full_name": "", "description": "", "value_description": ""}
    if not examples:
        removed["examples"] = []
    tables = [
        Table(name=t.name, columns=[c.model_copy(update=removed) for c in t.columns])
        for t in schema.tables
    ]
    return Schema(db_id=schema.db_id, tables=tables)


@dataclass(frozen=True)
class FittedSchema:
    text: str
    tokens: int
    step: int  # 0: đầy đủ, 1-3: bớt mô tả và giá trị mẫu, 4: chỉ tên cột, 5: bỏ cột
    fits: bool
    kept: frozenset[Key]


def line_counter(count: Count) -> Callable[[list[str]], int]:
    """Đếm token theo từng dòng và nhớ lại, vì các dòng schema lặp lại rất nhiều."""
    cached = lru_cache(maxsize=500_000)(lambda line: count(line + "\n"))
    return lambda lines: sum(cached(line) for line in lines)


def fit_schema(
    schema: Schema,
    question: str,
    evidence: str,
    budget: int,
    count_lines: Callable[[list[str]], int],
    short_chars: int = 80,
) -> FittedSchema:
    columns = {(t.name, c.name): c for t in schema.tables for c in t.columns}

    def attempt(step: int, options: RenderOptions) -> FittedSchema:
        lines = schema_lines(schema, options)
        tokens = count_lines(lines)
        kept = frozenset(columns.keys() - options.dropped)
        return FittedSchema("\n".join(lines), tokens, step, tokens <= budget, kept)

    for step, options in enumerate(
        (RenderOptions(), RenderOptions(short_chars), RenderOptions(short_chars, 1))
    ):
        fitted = attempt(step, options)
        if fitted.fits:
            return fitted

    scores = score_columns(schema, question, evidence)
    order = {key: i for i, key in enumerate(columns)}
    ranked = sorted(columns, key=lambda k: (scores[k], -order[k]))
    keys = {k for k, c in columns.items() if c.primary_key or c.references}
    lowered = {(t.lower(), c.lower()): (t, c) for t, c in columns}
    for column in columns.values():
        if column.references:
            target = lowered.get(tuple(n.lower() for n in column.references))
            keys |= {target} if target else set()
    removable = [k for k in ranked if k not in keys]

    def smallest(step: int, make: Callable[[int], RenderOptions], most: int) -> FittedSchema:
        """Tìm số cột ít nhất phải động tới để vừa budget."""
        low, high = 0, most
        while low < high:
            middle = (low + high) // 2
            if attempt(step, make(middle)).fits:
                high = middle
            else:
                low = middle + 1
        return attempt(step, make(low))

    fitted = smallest(
        3, lambda n: RenderOptions(short_chars, 1, frozenset(ranked[:n])), len(ranked)
    )
    if fitted.fits:
        return fitted
    lines = compact_lines(schema)
    if (tokens := count_lines(lines)) <= budget:
        return FittedSchema("\n".join(lines), tokens, 4, True, frozenset(columns))
    return smallest(
        5,
        lambda n: RenderOptions(short_chars, 1, frozenset(ranked), frozenset(removable[:n])),
        len(removable),
    )
