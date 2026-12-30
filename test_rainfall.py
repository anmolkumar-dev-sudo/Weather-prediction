import unittest
from rainfall import average_rainfall_mm as average


class RainfallTests(unittest.TestCase):
    def test_no_readings(self):
        self.assertIsNone(average([]))
        self.assertIsNone(average([None, None]))

    def test_dry_day_counts(self):
        self.assertEqual(average([0, 10]), 5)

    def test_missing_day_is_excluded(self):
        self.assertEqual(average([None, 4, 10]), 7)

    def test_fractional_mean(self):
        self.assertEqual(average([1, 2]), 1.5)


if __name__ == "__main__":
    unittest.main()
