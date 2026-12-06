import unittest

from run import check_config


class ConfigValidationTests(unittest.TestCase):
    def test_valid_configuration(self):
        config = {
            "TWILIO_SID": "AC" + "x" * 32,
            "TWILIO_TOKEN": "placeholder",
            "TWILIO_FROM": "+15551234567",
            "ALERT_TO": "+919876543210",
        }
        self.assertEqual(check_config(config), [])

    def test_missing_values_are_reported(self):
        config = {key: "" for key in ("TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM", "ALERT_TO")}
        self.assertEqual(len(check_config(config)), 4)

    def test_invalid_phone_number_is_reported(self):
        config = {
            "TWILIO_SID": "AC" + "x" * 32,
            "TWILIO_TOKEN": "placeholder",
            "TWILIO_FROM": "555-1234",
            "ALERT_TO": "+919876543210",
        }
        self.assertTrue(any("TWILIO_FROM" in problem for problem in check_config(config)))


if __name__ == "__main__":
    unittest.main()
