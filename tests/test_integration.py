import unittest

from src.service.detect import detect_url_risk


class TestIntegration(unittest.TestCase):
    def test_high_risk_with_fetcher(self):
        res = detect_url_risk('http://bit.ly/login-secure')
        self.assertIn('probability', res)
        self.assertIn('risk_level', res)
        self.assertTrue(len(res['evidences']) >= 3)


if __name__ == '__main__':
    unittest.main()

