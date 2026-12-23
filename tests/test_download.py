import pytest

from text2sql.download import download

DATA = bytes(range(256)) * 10


def test_download_joins_chunks(tmp_path):
    dest = tmp_path / "a.zip"
    download("u", dest, len(DATA), chunk_bytes=100, fetch=lambda u, s, e: DATA[s : e + 1])
    assert dest.read_bytes() == DATA
    assert [p.name for p in tmp_path.iterdir()] == ["a.zip"]


def test_download_resumes_after_failure(tmp_path):
    dest, seen = tmp_path / "a.zip", []

    def broken(url, start, end):
        if start >= 1000:
            raise OSError("mất mạng")
        return DATA[start : end + 1]

    def good(url, start, end):
        seen.append(start)
        return DATA[start : end + 1]

    options = {"chunk_bytes": 100, "connections": 1, "attempts": 1}
    with pytest.raises(OSError):
        download("u", dest, len(DATA), fetch=broken, **options)
    assert not dest.exists()
    download("u", dest, len(DATA), fetch=good, **options)
    assert dest.read_bytes() == DATA
    assert min(seen) == 1000
