import io
import unittest
from unittest.mock import patch

from PIL import Image
from app import MAX_IMAGE_BYTES, create_app


def image_file(format="JPEG", size=(80, 60)):
    output = io.BytesIO()
    Image.new("RGB", size, "white").save(output, format=format)
    output.seek(0)
    return output


class FakeDetector:
    def detect(self, frame, threshold):
        return {"detections": [], "width": frame.shape[1], "height": frame.shape[0], "inference_ms": 1}


class AppTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeDetector()
        self.app = create_app(self.model)
        self.client = self.app.test_client()

    def post(self, image=None, **fields):
        response = self.client.post('/api/detect', data={"image": (image or image_file(), 'test.jpg'), **fields})
        self.addCleanup(response.close)
        self.addCleanup(response.request.close)
        self.addCleanup(response.request.environ['wsgi.input'].close)
        return response

    def test_page_health_and_security_headers(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        health = self.client.get('/healthz')
        self.assertEqual(health.json['status'], 'ok')
        self.assertIn("frame-ancestors 'none'", health.headers['Content-Security-Policy'])

    def test_valid_formats(self):
        for format in ('JPEG', 'PNG', 'WEBP'):
            response = self.post(image_file(format))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json['width'], 80)

    def test_missing_invalid_and_unsupported_images(self):
        self.assertEqual(self.client.post('/api/detect').status_code, 400)
        self.assertEqual(self.post(io.BytesIO(b'bad image')).status_code, 400)
        self.assertEqual(self.post(image_file('GIF')).status_code, 415)

    def test_bad_thresholds(self):
        for threshold in ('nan', 'inf', 'abc', '0', '1'):
            self.assertEqual(self.post(confidence=threshold).status_code, 400)

    def test_upload_limits(self):
        self.assertEqual(self.post(io.BytesIO(b'x' * 4_500_000)).status_code, 413)
        with patch('app.Image.MAX_IMAGE_PIXELS', 100):
            self.assertEqual(self.post().status_code, 413)

    def test_file_limit_leaves_room_for_multipart(self):
        jpeg = image_file().getvalue()
        at_limit = jpeg + b'\0' * (MAX_IMAGE_BYTES - len(jpeg))
        self.assertEqual(self.post(io.BytesIO(at_limit)).status_code, 200)
        response = self.post(io.BytesIO(at_limit + b'\0'))
        self.assertEqual(response.status_code, 413)
        self.assertIn('4 MB', response.json['error'])

    def test_image_spanning_multiple_multipart_chunks(self):
        jpeg = image_file().getvalue()
        response = self.post(io.BytesIO(jpeg + b'\0' * 160_000))
        self.assertEqual(response.status_code, 200)

    def test_resize(self):
        response = self.post(image_file(size=(2000, 1000)))
        self.assertEqual((response.json['width'], response.json['height']), (1280, 640))

    def test_busy(self):
        with patch.object(self.model, 'detect', return_value=None):
            response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers['Retry-After'], '1')

    def test_internal_error_is_not_exposed(self):
        with patch.object(self.model, 'detect', side_effect=RuntimeError('internal secret')):
            with self.assertLogs(self.app.logger, level='ERROR'):
                response = self.post()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn('internal secret', response.get_data(as_text=True))


if __name__ == '__main__':
    unittest.main()
