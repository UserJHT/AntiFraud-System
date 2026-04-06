import unittest
import base64

from fastapi.testclient import TestClient
from src.service.api import app


class TestAPIEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_detect_sms(self):
        payload = {'text': '請驗證賬戶並點擊 https://bit.ly/login'}
        r = self.client.post('/detect/sms', json=payload)
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn('probability', data)

    def test_detect_audio(self):
        audio = base64.b64encode(b'\x00\x00').decode('ascii')
        payload = {'audio_base64': audio}
        r = self.client.post('/detect/audio', json=payload)
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn('risk_level', data)

    def test_detect_fuse(self):
        audio = base64.b64encode(b'\x00\x00').decode('ascii')
        payload = {'url': 'http://bit.ly/login', 'text': '驗證', 'audio_base64': audio}
        r = self.client.post('/detect/fuse', json=payload)
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn('evidences', data)


if __name__ == '__main__':
    unittest.main()
