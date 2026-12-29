import os
import tempfile
from pathlib import Path

from agenteval.core.exceptions import StorageError


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to path using a temp file, fsync, and os.replace."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StorageError(f"Failed to create directory {path.parent}: {exc}") from exc

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise StorageError(f"Failed to write {path}: {exc}") from exc


def read_text(path: Path) -> str:
    """Read UTF-8 text from path, raising StorageError on missing or unreadable files."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise StorageError(f"Failed to read {path}: {exc}") from exc
