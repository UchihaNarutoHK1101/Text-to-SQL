"""Nơi DUY NHẤT tạo prompt và đọc câu trả lời. Train, chấm điểm và demo đều dùng chung."""

import re
from functools import lru_cache

from text2sql.paths import PROJECT_ROOT


@lru_cache
def _template(name: str) -> str:
    return (PROJECT_ROOT / "prompts" / f"{name}.md").read_text(encoding="utf-8").strip()


def build_messages(
    schema_text: str, evidence: str, question: str, template: str = "generate"
) -> list[dict[str, str]]:
    content = _template(template).format(
        schema=schema_text, evidence=evidence or "None", question=question
    )
    return [{"role": "user", "content": content}]


def build_repair_messages(
    schema_text: str, evidence: str, question: str, sql: str, feedback: str, template: str
) -> list[dict[str, str]]:
    content = _template(template).format(
        schema=schema_text,
        evidence=evidence or "None",
        question=question,
        sql=sql,
        feedback=feedback,
    )
    return [{"role": "user", "content": content}]


def format_answer(sql: str) -> str:
    return f"```sql\n{sql}\n```"


def has_closed_sql(text: str) -> bool:
    """Đã viết xong một khối ```sql, phần sau đó chỉ là giải thích."""
    return bool(re.search(r"```(?:sql|sqlite)\b.*?```", text, re.DOTALL | re.IGNORECASE))


def extract_sql(text: str) -> str:
    """Lấy khối ```sql cuối cùng. Khối chưa đóng (hết lượt sinh) vẫn lấy phần đã có."""
    for fence in (r"```(?:sql|sqlite)\b", r"```\w*"):
        blocks = re.findall(rf"{fence}[ \t]*\n?(.*?)(?:```|\Z)", text, re.DOTALL | re.IGNORECASE)
        if found := [b.strip() for b in blocks if b.strip()]:
            return found[-1]
    return text.strip()
