import sqlite3
import time

import pytest

from text2sql.executor import columns_read, run_sql
from text2sql.guard import check_sql

BLOCKED = [
    "DROP TABLE city",
    "DELETE FROM city",
    "UPDATE city SET name = 'x'",
    "INSERT INTO city VALUES (9, 'x')",
    "CREATE TABLE t (a)",
    "ALTER TABLE city ADD COLUMN x",
    "ATTACH DATABASE 'x.db' AS x",
    "PRAGMA table_info(city)",
    "PRAGMA writable_schema = 1",
    "VACUUM",
    "EXPLAIN SELECT 1",
    "SELECT 1; DROP TABLE city",
    "SELECT 1; SELECT 2",
    "WITH a AS (SELECT 1) DELETE FROM city",
    "",
    "xin chào",
    "SELECT FROM WHERE (",
]
ENDLESS = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT {} FROM c"


@pytest.mark.parametrize("sql", BLOCKED)
def test_guard_blocks(sql, shop_db):
    assert check_sql(sql)
    assert run_sql(shop_db, sql).status == "blocked"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM city;",
        "select name from city -- ghi chú",
        "SELECT 1 UNION SELECT 2",
        "WITH a AS (SELECT id FROM city) SELECT count(*) FROM a",
        "SELECT replace(name, 'a', 'b') FROM city",
        "SELECT `Unit Price` FROM `order`",
    ],
)
def test_guard_allows_reads(sql, shop_db):
    assert check_sql(sql) is None
    assert run_sql(shop_db, sql).status == "ok"


def test_authorizer_blocks_what_guard_misses(shop_db, monkeypatch):
    monkeypatch.setattr("text2sql.executor.check_sql", lambda sql: None)
    for sql in ("DELETE FROM city", "PRAGMA table_info(city)", "ATTACH DATABASE ':memory:' AS x"):
        assert run_sql(shop_db, sql).status == "blocked"
    assert len(run_sql(shop_db, "SELECT * FROM city").rows) == 5


def test_statuses(shop_db):
    assert run_sql(shop_db, "SELECT id FROM city WHERE id > 99").status == "empty"
    failed = run_sql(shop_db, "SELECT nope FROM city")
    assert failed.status == "error"
    assert "nope" in failed.error


@pytest.mark.parametrize("columns", ["count(*)", "x"])
def test_endless_query_times_out(shop_db, columns):
    started = time.monotonic()
    result = run_sql(shop_db, ENDLESS.format(columns), timeout_s=0.3)
    assert result.status == "timeout"
    assert result.rows == []
    assert time.monotonic() - started < 3


def test_row_limit_is_an_error_not_a_cut(shop_db):
    result = run_sql(shop_db, ENDLESS.format("x"), row_limit=20_000)
    assert (result.status, result.rows) == ("error", [])


def test_max_rows_only_cuts_when_asked(shop_db):
    assert len(run_sql(shop_db, "SELECT id FROM city", max_rows=2).rows) == 2
    assert len(run_sql(shop_db, "SELECT id FROM city").rows) == 5


def test_bad_utf8_does_not_fail(tmp_path):
    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t AS SELECT CAST(x'ff41' AS TEXT) AS a")
    conn.commit()
    conn.close()
    assert run_sql(path, "SELECT a FROM t").rows == [("\ufffdA",)]


def test_columns_read_sees_through_aliases(shop_db):
    sql = 'SELECT c.name FROM (SELECT city_id FROM "order") o JOIN city c ON c.id = o.city_id'
    seen = columns_read(shop_db, sql)
    assert {("city", "name"), ("city", "id"), ("order", "city_id")} <= seen
    assert ("order", "note") not in seen
