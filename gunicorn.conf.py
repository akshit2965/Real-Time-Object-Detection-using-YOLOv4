import os

# Keep a terminal space in the project directory from being stripped by Gunicorn.
chdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")
bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = 1  # Each worker would otherwise allocate another full YOLOv4 model.
worker_class = "gthread"
threads = 4
timeout = 120
graceful_timeout = 30
accesslog = "-"
errorlog = "-"
