"""Download the official weights atomically and verify their SHA-256."""
import hashlib
from pathlib import Path
import tempfile
import urllib.request

TARGET = Path(__file__).resolve().parents[1] / "yolov4.weights"
URL = "https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4.weights"
SHA256 = "e8a4f6c62188738d86dc6898d82724ec0964d0eb9d2ae0f0a9d53d65d108d562"
TINY_URL = "https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4-tiny.weights"
TINY_SHA256 = "cf9fbfd0f6d4869b35762f56100f50ed05268084078805f0e7989efe5bb8ca87"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_weights(target=TARGET, *, tiny=False):
    target = Path(target)
    checksum, url = (TINY_SHA256, TINY_URL) if tiny else (SHA256, URL)
    if target.exists() and digest(target) == checksum:
        print(f"{target.name} verified.")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        print(f"Downloading {target.name}…", flush=True)
        with urllib.request.urlopen(url, timeout=120) as source, temporary.open("wb") as output:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
        if digest(temporary) != checksum:
            raise RuntimeError("Weights checksum mismatch. Download was discarded.")
        temporary.replace(target)
        print(f"{target.name} downloaded and verified.")
        return target
    finally:
        temporary.unlink(missing_ok=True)


def main():
    ensure_weights()


if __name__ == "__main__":
    main()
