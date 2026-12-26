import unittest

import web_app


class WebStatusTests(unittest.TestCase):
    def setUp(self):
        self.client = web_app.app.test_client()
        self.headers = {"X-Dashboard-Token": web_app.DASHBOARD_TOKEN}

    def test_status_reports_detector_mode_field(self):
        status = self.client.get("/api/status", headers=self.headers).get_json()
        self.assertIn("detector_mode", status)
        self.assertIn("low_light", status)

    def test_status_requires_token(self):
        self.assertEqual(self.client.get("/api/status").status_code, 403)

    def test_status_never_contains_credentials(self):
        text = self.client.get("/api/status", headers=self.headers).get_data(as_text=True)
        for name in ("TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM", "ALERT_TO"):
            self.assertNotIn(name, text)


if __name__ == "__main__":
    unittest.main()
