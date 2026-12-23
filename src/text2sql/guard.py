"""Chặn mọi câu lệnh không phải truy vấn đọc, trước khi SQL chạm tới database."""

import sqlglot
from sqlglot import exp

WRITE_NODES = (
    exp.Alter,
    exp.Attach,
    exp.Command,
    exp.Create,
    exp.Delete,
    exp.Detach,
    exp.Drop,
    exp.Insert,
    exp.Into,
    exp.Merge,
    exp.Pragma,
    exp.Update,
)


def check_sql(sql: str) -> str | None:
    """Trả None nếu SQL được phép chạy, ngược lại trả lý do chặn."""
    try:
        parsed = sqlglot.parse(sql, dialect="sqlite")
    except (sqlglot.errors.SqlglotError, RecursionError) as error:
        return f"Không đọc được SQL: {str(error).splitlines()[0]}"
    statements = [s for s in parsed if s is not None and not isinstance(s, exp.Semicolon)]
    if len(statements) != 1:
        return f"Cần đúng một câu lệnh, nhận được {len(statements)}"
    if not isinstance(statements[0], exp.Query):
        return "Chỉ cho phép truy vấn SELECT"
    found = statements[0].find(*WRITE_NODES)
    if found is not None:
        return f"Không cho phép {found.key.upper()}"
    return None
