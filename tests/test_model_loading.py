import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from detector import Detector
from scripts import download_weights


class ModelLoadingTests(unittest.TestCase):
    def test_cached_weights_are_verified_and_reused(self):
        content = b'test model fixture'
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'yolov4.weights'
            target.write_bytes(content)
            with patch.object(download_weights, 'SHA256', hashlib.sha256(content).hexdigest()), patch.object(download_weights.urllib.request, 'urlopen') as fetch:
                self.assertEqual(download_weights.ensure_weights(target), target)
                fetch.assert_not_called()

    def test_download_is_atomic_and_verified(self):
        content = b'test model fixture'
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'yolov4.weights'
            with patch.object(download_weights, 'SHA256', hashlib.sha256(content).hexdigest()), patch.object(download_weights.urllib.request, 'urlopen', return_value=io.BytesIO(content)):
                self.assertEqual(download_weights.ensure_weights(target).read_bytes(), content)
            self.assertEqual(list(Path(directory).glob('*.download')), [])

    def test_invalid_download_is_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'yolov4.weights'
            with patch.object(download_weights.urllib.request, 'urlopen', return_value=io.BytesIO(b'invalid')):
                with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                    download_weights.ensure_weights(target)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(directory).glob('*.download')), [])

    def test_vercel_loads_once_from_temporary_storage(self):
        network = Mock()
        network.getUnconnectedOutLayersNames.return_value = ['output']
        network.forward.return_value = []
        with patch.dict('os.environ', {'VERCEL': '1'}), patch('detector.ensure_weights', side_effect=lambda path: path) as weights, patch('detector.cv2.dnn.readNetFromDarknet', return_value=network):
            detector = Detector()
            self.assertFalse(detector.ready)
            weights.assert_not_called()
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            detector.detect(frame)
            detector.detect(frame)
            self.assertTrue(detector.ready)
            weights.assert_called_once_with(Path(tempfile.gettempdir()) / 'object-lens' / 'yolov4.weights')

    def test_failed_initialization_can_be_retried(self):
        detector = Detector()
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        with patch('detector.ensure_weights', side_effect=OSError('download unavailable')):
            with self.assertRaises(OSError):
                detector.detect(frame)
        self.assertFalse(detector.ready)
        self.assertFalse(detector.lock.locked())
