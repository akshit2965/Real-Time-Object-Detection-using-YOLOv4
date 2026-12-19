# Object Lens — YOLOv4 object detection

A responsive Flask web app for webcam detection and image uploads. It includes start/stop controls, confidence filtering, bounding boxes, and detection results. The interface adapts to phone, tablet, and desktop screens. Phones request the rear camera when available.

Browser camera frames are sent to the Python server for inference. Images are not retained by the application after processing. Detection speed depends on the server CPU and network. This is a small demo deployment with one inference per model running at a time, and busy requests receive a retry message.

## Camera performance

Camera mode uses [YOLOv4-tiny](https://github.com/AlexeyAB/darknet) at 416 × 416 network input for faster CPU inference. Image uploads retain the full YOLOv4 model. Tiny can miss small objects and is less accurate than the full model.

The browser displays native video independently of detection, requesting up to 30 fps where supported. A transparent canvas overlays the latest boxes. Detection frames are capped at 640 pixels on the longest side and JPEG quality 0.7. Only one request is in flight; the next captures a fresh frame, with a maximum of four requests per second and exponential backoff on errors. Old boxes expire after 1.5 seconds without an update. Stopping or hiding the tab releases the camera and aborts the outstanding request.

A local warm benchmark on the Darknet dog sample measured median inference of 98 ms for full YOLOv4 and 13 ms for YOLOv4-tiny over three measured runs each. These are local CPU measurements, not a guaranteed camera frame rate. Network latency and server load determine detection update speed; the displayed response timing includes the network request. Phone camera behavior still depends on the device/browser.

## Run locally

Use Python 3.12 or 3.13. From this folder, run the following commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_weights.py
python app.py
```

Open http://localhost:8000 on this computer. Choose an image or click **Start camera** and allow browser camera access. Click **Stop camera** to end detection. The camera also stops when the tab becomes hidden. Press **Ctrl+C** in the terminal to stop the server.

For the production server on macOS or Linux, use `python serve.py`. This launcher also handles the trailing space in the original project folder name. On Windows use Docker for production.

If port 8000 is already in use, run `PORT=8001 python app.py` on macOS/Linux and open http://localhost:8001.

## Deploy to Vercel

Import `akshit2965/Real-Time-Object-Detection-using-YOLOv4` on Vercel and select your Hobby account for a personal demo. Use the following settings. The repository supplies the build command and entry point automatically.

| Setting | Value |
| --- | --- |
| Project name | `yolov4-object-detection` |
| Branch | `main` |
| Root directory | `./` |
| Application preset | Flask |
| Build command | `python scripts/build_vercel.py` (from `vercel.json`) |
| Install command | Automatic, leave override off |
| Output directory | Unset, leave override off |
| Python version | 3.12 (from `.python-version`) |
| Optional environment variable | `OPENCV_THREADS=1` |

If you entered the earlier download-only build command in the dashboard, clear that override or replace it with `python scripts/build_vercel.py`. The new build script also copies the frontend assets to `public/static/` for the CDN. `pyproject.toml` selects `wsgi:app`, which exports the Flask app. The model configuration and templates are included in the function bundle. The large weights file is excluded. Dependencies are explicitly declared in `pyproject.toml`, which Vercel prioritizes over `requirements.txt`. Do not set a custom start command or `PORT` on Vercel.

After the build completes, open the assigned HTTPS URL on desktop and mobile. Check `/healthz`, upload an image, and test camera start/stop. Public deployment: https://real-time-object-detection-pink.vercel.app. Image detection has been verified on the deployed service.

The first camera detection on each new Vercel instance downloads approximately 23 MiB of YOLOv4-tiny weights. The first image upload downloads approximately 246 MiB of full YOLOv4 weights. Both downloads come from the official release, are checksum verified, and are cached in temporary storage. Later detections on the same instance reuse the model. The page and health endpoint can load before the model is ready. Cold starts can take a few minutes and require access to the release download. The weights are excluded from the function bundle to leave room for Python dependencies. Uploads are capped at 4 MB with room for multipart overhead below Vercel's 4.5 MB request limit. Hobby usage is subject to its included quotas, and model startup can make the first request slower. Review build output and hosting limits before increasing traffic.

References — [Vercel Flask deployment](https://vercel.com/docs/frameworks/backend/flask) and [function limits](https://vercel.com/docs/functions/limitations).

## Deploy to Render

The included `render.yaml` provisions a Docker web service. It selects the **paid Standard plan** to give the full YOLOv4 model more memory than a small free instance. Review the current cost in Render before creating the service. No hosting service has been created by preparing these files.

1. Push this project to a GitHub repository. Include the Python files, `scripts/`, `static/`, `templates/`, `requirements.txt`, `Dockerfile`, `gunicorn.conf.py`, `render.yaml`, `coco.names`, and `yolov4.cfg`. Do not upload `.venv/` or `yolov4.weights`.
2. In Render, select **New → Blueprint** and connect the repository. Render reads `render.yaml`.
3. Review the plan and create the service. The Docker build downloads the official YOLOv4 weights and verifies their SHA-256 checksum. The download is approximately 246 MiB, so the first build can take several minutes.
4. Wait until the service is healthy, then open the assigned `https://…onrender.com` URL.
5. Open that same HTTPS URL on a phone or desktop. Upload an image, then test **Start camera**, camera permission, and **Stop camera** on each device.

The public HTTPS URL is shared across devices. `localhost` only refers to the device opening it, so the local preview URL is not a public mobile link. HTTPS is needed for browser camera access outside localhost. Camera permission still depends on the browser and device. Uploaded images can be used when a camera is unavailable.

Official references: [Render Flask hosting](https://render.com/docs/deploy-flask), [Render Blueprint configuration](https://render.com/docs/blueprint-spec), and [Flask with Gunicorn](https://flask.palletsprojects.com/en/stable/deploying/gunicorn/).

## Deploy with Docker elsewhere

```bash
docker build -t object-lens .
docker run --rm -p 8000:8000 -e PORT=8000 object-lens
```

Open http://localhost:8000. For public access, put the container behind your hosting provider's HTTPS endpoint. Start with at least 2 GB memory and measure under your expected load. The container runs as a non-root user, uses Gunicorn, and includes a health check. `PORT` defaults to 8000 and `OPENCV_THREADS` defaults to 2. Keep one Gunicorn worker to avoid duplicating the model in memory. Multiple users share the inference worker.

## Checks

```bash
python -m unittest discover -s tests -v
python -m pip check
node --check static/app.js
node --test tests/camera-loop.test.cjs
```

The automated tests cover valid uploads, invalid images, unsupported formats, oversized inputs, confidence validation, resizing, busy responses, health checks, and safe errors. Browser checks used the actual YOLOv4 weights and the [Darknet dog sample](https://github.com/pjreddie/darknet/blob/master/data/dog.jpg), with desktop and narrow mobile viewports. Real phone camera behavior and a hosted Linux container still need checking on the target device and hosting service. Docker was unavailable in the development environment.

## API

- `GET /healthz` returns application liveness and a `model_loaded` flag. Model readiness becomes true after a successful first detection.
- `POST /api/detect` takes multipart `image`, optional `mode` (`image` by default, or `camera` for YOLOv4-tiny), and optional `confidence` from 0.1 to 0.95. Returns image dimensions, detections with pixel boxes, and inference time. JPEG, PNG and WebP are supported. Uploads are limited to 4 MB (4,000,000 bytes) and 16 megapixels. Images are resized to fit 1280 × 1280 before inference, or 640 × 640 in camera mode.

There is no user account system or persistent upload storage. Any visitor with the deployed URL can use the detector. For larger public deployments, add provider-level rate limiting and scale inference capacity based on measured traffic.

## Desktop script

The original `object.py` remains available. Use a separate environment because desktop OpenCV and headless OpenCV share the same Python module.

```bash
python -m venv .venv-desktop
source .venv-desktop/bin/activate
python -m pip install -r requirements-desktop.txt
python object.py
```

Use `python object.py --camera 1` for another webcam. Press **Q** in the detection window to exit, or **Ctrl+C** in the terminal.

## Model

YOLOv4 uses 80 COCO categories and can miss or misidentify objects. The full weights are downloaded from the [official Darknet release](https://github.com/AlexeyAB/darknet/releases/tag/yolov4) and excluded from Git. The configuration and class names are included.

## Author

Akshit Dhiman
