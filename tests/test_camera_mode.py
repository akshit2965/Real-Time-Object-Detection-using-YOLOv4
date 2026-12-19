import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from app import create_app
from detector import Detector


class CameraModeTests(unittest.TestCase):
    def setUp(self):
        self.full = Mock()
        self.tiny = Mock()
        self.full.detect.return_value = {'model': 'yolov4'}
        self.tiny.detect.return_value = {'model': 'yolov4-tiny'}
        self.client = create_app(self.full, self.tiny).test_client()

    def post(self, **fields):
        image = io.BytesIO()
        Image.new('RGB', (1600, 1200), 'white').save(image, format='JPEG')
        image.seek(0)
        response = self.client.post('/api/detect', data={'image': (image, 'camera.jpg'), **fields})
        self.addCleanup(response.close)
        self.addCleanup(response.request.close)
        self.addCleanup(response.request.environ['wsgi.input'].close)
        return response

    def test_camera_routes_to_tiny_and_bounds_frame_size(self):
        self.assertEqual(self.post(mode='camera').json['model'], 'yolov4-tiny')
        self.full.detect.assert_not_called()
        frame, threshold = self.tiny.detect.call_args.args
        self.assertEqual(frame.shape[:2], (480, 640))
        self.assertEqual(threshold, 0.5)

    def test_upload_keeps_full_model(self):
        self.assertEqual(self.post().json['model'], 'yolov4')
        self.tiny.detect.assert_not_called()
        self.assertEqual(self.full.detect.call_args.args[0].shape[:2], (960, 1280))

    def test_unknown_mode_is_rejected(self):
        self.assertEqual(self.post(mode='untrusted').status_code, 400)
        self.full.detect.assert_not_called()
        self.tiny.detect.assert_not_called()

    def test_tiny_is_loaded_once_from_its_own_cache(self):
        network = Mock()
        network.getUnconnectedOutLayersNames.return_value = ['output']
        network.forward.return_value = []
        with patch.dict('os.environ', {'VERCEL': '1'}), patch('detector.ensure_weights', side_effect=lambda path, **kwargs: path) as weights, patch('detector.cv2.dnn.readNetFromDarknet', return_value=network) as read:
            detector = Detector(tiny=True)
            self.assertFalse(detector.ready)
            for _ in range(2):
                detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
            weights.assert_called_once_with(Path(tempfile.gettempdir()) / 'object-lens' / 'yolov4-tiny.weights', tiny=True)
            self.assertTrue(read.call_args.args[0].endswith('yolov4-tiny.cfg'))
            self.assertTrue(detector.ready)
