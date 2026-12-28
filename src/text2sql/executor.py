"""Chạy SQL trên SQLite ở chế độ chỉ đọc, có giới hạn thời gian."""

import sqlite3
import time
from pathlib import Path

from text2sql.guard import check_sql
from text2sql.types import ExecutionResult

ALLOWED = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
FETCH_SIZE = 10_000
TOO_MANY_ROWS = "Kết quả quá"


def connect_read_only(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def run_sql(
    db_path: Path,
    sql: str,
    timeout_s: float = 30.0,
    max_rows: int | None = None,
    row_limit: int = 5_000_000,
) -> ExecutionResult:
    """Kiểm tra bằng guard rồi chạy.

    `max_rows` cắt bớt kết quả, chỉ dùng cho demo và phản hồi sửa lỗi; chấm điểm phải để None.
    `row_limit` không cắt: vượt quá thì trả trạng thái error, để không hết RAM.
    """
    reason = check_sql(sql)
    if reason is not None:
        return ExecutionResult("blocked", error=reason)

    started = time.monotonic()
    deadline = started + timeout_s
    denied = False

    def authorize(action: int, *_: object) -> int:
        nonlocal denied
        if action in ALLOWED:
            return sqlite3.SQLITE_OK
        denied = True
        return sqlite3.SQLITE_DENY

    def result(status, rows=(), error=None) -> ExecutionResult:
        return ExecutionResult(status, list(rows), error, time.monotonic() - started)

    conn = connect_read_only(db_path)
    try:
        conn.set_authorizer(authorize)
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        cursor = conn.execute(sql)
        rows: list[tuple] = []
        while max_rows is None or len(rows) < max_rows:
            size = FETCH_SIZE if max_rows is None else min(FETCH_SIZE, max_rows - len(rows))
            batch = cursor.fetchmany(size)
            if not batch:
                break
            rows += batch
            if time.monotonic() > deadline:
                return result("timeout", error=f"Quá {timeout_s:g} giây")
            if len(rows) > row_limit:
                return result("error", error=f"{TOO_MANY_ROWS} {row_limit} dòng")
        return result("ok" if rows else "empty", rows)
    except (sqlite3.Error, sqlite3.Warning, OverflowError, MemoryError) as error:
        if denied:
            return result("blocked", error=str(error))
        if time.monotonic() > deadline:
            return result("timeout", error=f"Quá {timeout_s:g} giây")
        return result("error", error=str(error) or type(error).__name__)
    finally:
        conn.close()


def columns_read(db_path: Path, sql: str) -> set[tuple[str, str]]:
    """Các cặp (bảng, cột) mà SQLite thật sự đọc khi biên dịch câu SQL. Không chạy câu đó.

    Cột rỗng nghĩa là chỉ dùng tới bảng, ví dụ COUNT(*).
    SELECT * tính là đọc mọi cột.
    """
    if (reason := check_sql(sql)) is not None:
        raise ValueError(reason)
    seen: set[tuple[str, str]] = set()

    def authorize(action: int, table: str | None, column: str | None, *_: object) -> int:
        if action == sqlite3.SQLITE_READ and table:
            seen.add((table, column or ""))
        return sqlite3.SQLITE_OK if action in ALLOWED else sqlite3.SQLITE_DENY

    conn = connect_read_only(db_path)
    try:
        conn.set_authorizer(authorize)
        conn.execute("EXPLAIN " + sql).close()
    finally:
        conn.close()
    return seen
