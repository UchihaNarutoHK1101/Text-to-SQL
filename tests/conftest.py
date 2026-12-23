import sqlite3

import pytest


@pytest.fixture
def shop_db(tmp_path):
    """Database nhỏ có khóa ngoại, tên có dấu cách, BLOB và giá trị rỗng."""
    folder = tmp_path / "shop"
    (folder / "database_description").mkdir(parents=True)
    path = folder / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE city (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE "order" (
            id INTEGER PRIMARY KEY, city_id INTEGER REFERENCES city,
            "Unit Price" REAL, note TEXT, photo BLOB
        );
        INSERT INTO city VALUES (1, 'Hà Nội'), (2, 'Huế'), (3, 'Hà Nội'), (4, ''), (5, NULL);
        INSERT INTO "order" VALUES (1, 1, 9.5, 'it''s ok', x'00ff'), (2, 2, 3.0, NULL, x'01');
        """
    )
    conn.commit()
    conn.close()
    (folder / "database_description" / "City.csv").write_bytes(
        b"\xef\xbb\xbforiginal_column_name,column_name,column_description,data_format,"
        b"value_description\r\nName ,city name,the name of the city,text,\r\n"
    )
    (folder / "database_description" / "order.csv").write_bytes(
        b"original_column_name,column_name,column_description,data_format,value_description\r\n"
        b'unit price,,price in \x80,real,"high:\r\n > 5"\r\n'
    )
    return path
