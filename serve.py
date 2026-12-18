"""Start the production server, including from paths ending in whitespace."""
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    # Gunicorn validates its initial working directory before reading configuration.
    os.chdir(root.parent)
    from gunicorn.app.wsgiapp import run
    sys.argv = ["gunicorn", "--config", str(root / "gunicorn.conf.py"), "app:create_app()"]
    run()


if __name__ == "__main__":
    main()
