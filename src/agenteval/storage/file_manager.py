import os
import tempfile
from pathlib import Path

from agenteval.core.exceptions import StorageError
from agenteval.storage.contracts import ArtifactSerializer


def atomic_write_bytes(path: Path, content: bytes, *, overwrite: bool = True) -> None:
    """Atomically publish bytes from a same-directory temporary file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StorageError(f"Failed to create directory {path.parent}: {exc}") from exc

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            written = handle.write(content)
            if written != len(content):
                raise OSError(f"Incomplete write: wrote {written} of {len(content)} bytes")
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(tmp_path, path)
        else:
            lock_path = path.with_name(f".{path.name}.lock")
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.close(lock_fd)
                if path.exists():
                    raise FileExistsError(path)
                os.replace(tmp_path, path)
            finally:
                try:
                    lock_path.unlink()
                except OSError:
                    pass
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise StorageError(f"Failed to write {path}: {exc}") from exc


def atomic_write_text(path: Path, content: str, *, overwrite: bool = True) -> None:
    """Atomically write UTF-8 text to path."""
    try:
        encoded = content.encode("utf-8")
    except UnicodeError as exc:
        raise StorageError(f"Failed to encode text for {path}: {exc}") from exc
    atomic_write_bytes(path, encoded, overwrite=overwrite)


def read_bytes(path: Path) -> bytes:
    """Read bytes from a local file, normalizing filesystem failures."""
    try:
        return path.read_bytes()
    except OSError as exc:
        raise StorageError(f"Failed to read {path}: {exc}") from exc


def read_text(path: Path) -> str:
    """Read UTF-8 text from path, raising StorageError on missing or unreadable files."""
    try:
        return read_bytes(path).decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise StorageError(f"Failed to read {path}: {exc}") from exc


def write_artifact[PayloadT](
    path: Path, value: PayloadT, serializer: ArtifactSerializer[PayloadT]
) -> None:
    """Serialize and atomically write one artifact using its Phase 11.1 contract."""
    try:
        payload = serializer.dump(value)
        if not isinstance(payload, bytes):
            raise TypeError("ArtifactSerializer.dump() must return bytes.")
    except Exception as exc:
        raise StorageError(f"Failed to serialize artifact for {path}: {exc}") from exc
    atomic_write_bytes(path, payload)


def read_artifact[PayloadT](path: Path, serializer: ArtifactSerializer[PayloadT]) -> PayloadT:
    """Read and deserialize one artifact, normalizing invalid payload errors."""
    payload = read_bytes(path)
    try:
        return serializer.load(payload)
    except Exception as exc:
        raise StorageError(f"Failed to deserialize artifact at {path}: {exc}") from exc
