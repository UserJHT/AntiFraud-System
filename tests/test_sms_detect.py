import unittest

from src.sms.detect import detect_sms_risk


class TestSMSDetection(unittest.TestCase):
    def test_sms_low_risk(self):
        res = detect_sms_risk('您好，這是一條普通通知。')
        self.assertIn('probability', res)
        self.assertIn('risk_level', res)
        self.assertIsInstance(res['evidences'], list)

    def test_sms_high_risk(self):
        txt = '【銀行】您的賬戶需要驗證，請點擊 https://bit.ly/secure 登入並更新資料'
        res = detect_sms_risk(txt)
        self.assertGreaterEqual(res['probability'], 0.5)
        self.assertIn('evidences', res)


if __name__ == '__main__':
    unittest.main()
