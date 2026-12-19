"""Prepare CDN assets without bundling the large model weights."""
from pathlib import Path
import shutil


def main():
    root = Path(__file__).resolve().parents[1]
    # Keep the same /static URLs in Flask locally and on Vercel's CDN.
    shutil.copytree(root / "static", root / "public" / "static", dirs_exist_ok=True)
    print("Vercel static assets prepared. Weights are cached at runtime.")


if __name__ == "__main__":
    main()
