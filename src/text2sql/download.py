"""Tải file lớn theo từng khúc, nhiều kết nối, chạy tiếp được khi bị ngắt."""

import json
import threading
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from text2sql.paths import require_free_space

Fetch = Callable[[str, int, int], bytes]


def fetch_range(url: str, start: int, end: int) -> bytes:
    """Đọc byte từ start đến end, tính cả end."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise OSError(f"Server không hỗ trợ tải từng khúc: HTTP {response.status}")
        return response.read()


def _fetch_with_retry(fetch: Fetch, url: str, start: int, end: int, attempts: int) -> bytes:
    for attempt in range(attempts):
        try:
            data = fetch(url, start, end)
            if len(data) == end - start + 1:
                return data
            error: Exception = OSError(f"Thiếu dữ liệu ở byte {start}")
        except OSError as caught:
            error = caught
        if attempt + 1 < attempts:
            time.sleep(min(2**attempt, 30))
    raise error


def download(
    url: str,
    dest: Path,
    size: int,
    *,
    connections: int = 8,
    chunk_bytes: int = 8 * 1024**2,
    attempts: int = 8,
    fetch: Fetch = fetch_range,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Tải `url` về `dest`. Các khúc đã xong ghi trong file .state để lần sau bỏ qua."""
    if dest.exists() and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    state = dest.with_name(dest.name + ".state")
    done: set[int] = set()
    if part.exists() and state.exists():
        saved = json.loads(state.read_text(encoding="utf-8"))
        if saved["size"] == size and saved["chunk_bytes"] == chunk_bytes:
            done = set(saved["done"])
    total = -(-size // chunk_bytes)
    require_free_space((total - len(done)) * chunk_bytes / 1024**3, dest.parent)

    lock = threading.Lock()
    with part.open("r+b" if part.exists() else "w+b") as file:

        def work(index: int) -> None:
            start = index * chunk_bytes
            data = _fetch_with_retry(
                fetch, url, start, min(start + chunk_bytes, size) - 1, attempts
            )
            with lock:
                file.seek(start)
                file.write(data)
                file.flush()
                done.add(index)
                # Ghi file tạm rồi đổi tên, để mất điện giữa chừng không làm hỏng state.
                fresh = state.with_name(state.name + ".tmp")
                fresh.write_text(
                    json.dumps({"size": size, "chunk_bytes": chunk_bytes, "done": sorted(done)}),
                    encoding="utf-8",
                )
                fresh.replace(state)
                if on_progress:
                    on_progress(len(done), total)

        with ThreadPoolExecutor(connections) as pool:
            futures = [pool.submit(work, i) for i in range(total) if i not in done]
            try:
                for future in futures:
                    future.result()
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
    if part.stat().st_size != size:
        raise OSError(f"{part} dài {part.stat().st_size} byte, cần {size}")
    part.replace(dest)
    state.unlink()
    return dest
