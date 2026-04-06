import unittest

from src.feature.normalize import normalize
from src.feature.extract import extract_features
from src.service.detect import detect_url_risk


class TestURLDetection(unittest.TestCase):
    def test_normalize(self):
        u = normalize('HTTP://User@Example.COM:80/path//to/?b=2&a=1#frag')
        self.assertEqual(u, 'http://example.com/path/to?a=1&b=2')

    def test_feature_extraction(self):
        feats = extract_features('http://xn--pple-43d.com/login')
        self.assertIn('contains_punycode', feats)
        self.assertTrue(feats['contains_punycode'] in (0, 1))
        self.assertIn('keyword_hits', feats)

    def test_detection_output(self):
        safe = detect_url_risk('https://www.example.com/')
        risk = detect_url_risk('http://bit.ly/login-secure')
        self.assertIn('probability', safe)
        self.assertIn('risk_level', risk)
        self.assertIsInstance(risk['evidences'], list)
        self.assertGreaterEqual(risk['probability'], safe['probability'])


if __name__ == '__main__':
    unittest.main()

