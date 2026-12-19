"""WSGI entry point used by Vercel's Python runtime."""
from app import create_app

app = create_app()
