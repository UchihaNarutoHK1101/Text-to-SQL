import pytest

from text2sql.schema import (
    Column,
    Schema,
    Table,
    decode_csv,
    fit_schema,
    line_counter,
    read_schema,
    render_schema,
    score_columns,
)


@pytest.fixture
def shop(shop_db):
    return read_schema("shop", shop_db, shop_db.parent / "database_description")


def count_words(text):
    return len(text.split())


def test_read_schema(shop):
    city, order = shop.tables
    assert city.columns[0].primary_key
    assert city.columns[1].description == "the name of the city"
    assert city.columns[1].examples == ["Hà Nội", "Huế"]
    # Khóa ngoại không ghi cột đích thì trỏ tới khóa chính của bảng cha.
    assert order.columns[1].references == ["city", "id"]
    assert order.columns[2].description == "price in €"
    assert order.columns[2].value_description == "high: > 5"
    assert order.columns[4].examples == []


def test_reading_twice_gives_the_same_json(shop, shop_db):
    again = read_schema("shop", shop_db, shop_db.parent / "database_description")
    assert again.model_dump_json() == shop.model_dump_json()
    assert Schema.model_validate_json(shop.model_dump_json()) == shop


def test_examples_are_cut(shop_db):
    schema = read_schema("s", shop_db, shop_db.parent / "none", example_chars=2, example_values=1)
    assert schema.tables[0].columns[1].examples == ["Hà"]


def test_render(shop):
    assert render_schema(shop).splitlines() == [
        "Table city",
        "  id INTEGER, primary key, examples: 1, 2, 3",
        "  name TEXT, city name; the name of the city, examples: 'Hà Nội', 'Huế'",
        'Table "order"',
        "  id INTEGER, primary key, examples: 1, 2",
        "  city_id INTEGER, references city.id, examples: 1, 2",
        '  "Unit Price" REAL, price in €; high: > 5, examples: 9.5, 3.0',
        "  note TEXT, examples: 'it''s ok'",
        "  photo BLOB",
    ]


def test_decode_csv_falls_back_to_cp1252():
    assert decode_csv("é".encode("utf-8-sig")) == "é"
    assert decode_csv(b"\x93a\x94") == "“a”"


def wide_schema():
    filler = [
        Column(name=f"c{i}", type="TEXT", description="word " * 40, examples=["a", "b", "c"])
        for i in range(30)
    ]
    useful = Column(name="salary", type="REAL", description="money paid", examples=[1, 2, 3])
    key = Column(name="id", type="INTEGER", primary_key=True)
    link = Column(name="boss", type="INTEGER", references=["staff", "code"])
    code = Column(name="code", type="TEXT")
    return Schema(
        db_id="w", tables=[Table(name="staff", columns=[*filler, useful, key, link, code])]
    )


def test_fit_steps_get_stronger_as_budget_shrinks():
    schema, count = wide_schema(), line_counter(count_words)
    fitted = [
        fit_schema(schema, "What is the highest salary?", "", budget, count)
        for budget in (5000, 700, 640, 300, 40, 12)
    ]
    assert [f.step for f in fitted] == [0, 1, 2, 3, 4, 5]
    assert all(f.fits for f in fitted)
    assert all(f.tokens == count_words(f.text) for f in fitted)
    assert "money paid" in fitted[3].text  # Cột liên quan giữ mô tả lâu nhất
    assert len(fitted[3].kept) == 34  # Bước 3 chưa bỏ cột nào


def test_keys_survive_even_when_budget_is_impossible():
    fitted = fit_schema(wide_schema(), "salary", "", 1, line_counter(count_words))
    assert not fitted.fits
    # Khóa chính, khóa ngoại và cột được khóa ngoại trỏ tới.
    assert fitted.kept == {("staff", "id"), ("staff", "boss"), ("staff", "code")}


def test_score_prefers_named_columns():
    scores = score_columns(wide_schema(), "Average salary?", "")
    assert max(scores, key=scores.get) == ("staff", "salary")
