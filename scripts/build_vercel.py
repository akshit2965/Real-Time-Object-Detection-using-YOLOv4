"""Fetch verified model weights and prepare assets for Vercel's CDN."""
from pathlib import Path
import shutil

from download_weights import main as download_weights


def main():
    root = Path(__file__).resolve().parents[1]
    download_weights()
    # Keep the same /static URLs in Flask locally and on Vercel's CDN.
    shutil.copytree(root / "static", root / "public" / "static", dirs_exist_ok=True)
    print("Vercel model and static assets prepared.")


if __name__ == "__main__":
    main()
