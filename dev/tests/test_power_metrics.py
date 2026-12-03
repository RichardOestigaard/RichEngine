import plistlib
import unittest

from dev.benchmarks.power_metrics import flatten_sample, parse_plist_objects, summarize


def sample(elapsed_ns=200_000_000):
    return {
        "elapsed_ns": elapsed_ns,
        "thermal_pressure": "Nominal",
        "processor": {
            "cpu_power": 2100.0,
            "gpu_power": 5300.0,
            "ane_power": 140.0,
            "combined_power": 7540.0,
        },
    }


class PowerMetricsTest(unittest.TestCase):
    def test_flatten_power_units(self):
        row = flatten_sample(sample())
        self.assertAlmostEqual(row["cpu_power_w"], 2.1)
        self.assertAlmostEqual(row["gpu_power_w"], 5.3)
        self.assertAlmostEqual(row["ane_power_w"], 0.14)
        self.assertAlmostEqual(row["combined_power_w"], 7.54)
        self.assertAlmostEqual(row["gpu_energy_mj"], 1060.0)

    def test_energy_units_convert_to_power(self):
        document = sample()
        document["processor"] = {
            "cpu_energy": 420.0,
            "gpu_energy": 1060.0,
            "ane_energy": 28.0,
        }
        row = flatten_sample(document)
        self.assertAlmostEqual(row["cpu_power_w"], 2.1)
        self.assertAlmostEqual(row["gpu_power_w"], 5.3)
        self.assertAlmostEqual(row["ane_power_w"], 0.14)
        self.assertAlmostEqual(row["combined_power_w"], 7.54)

    def test_nul_separated_plist_stream(self):
        first = plistlib.dumps(sample())
        second = plistlib.dumps(sample())
        rows = parse_plist_objects(first + b"\0" + second + b"\0")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["thermal_pressure"], "Nominal")

    def test_summary_integrates_energy(self):
        rows = [flatten_sample(sample()), flatten_sample(sample())]
        result = summarize(rows)
        self.assertEqual(result["sample_count"], 2)
        self.assertAlmostEqual(result["mean_power_w"]["gpu"], 5.3)
        self.assertAlmostEqual(result["energy_j"]["gpu"], 2.12)
        self.assertEqual(result["thermal_pressure_samples"], {"Nominal": 2})


if __name__ == "__main__":
    unittest.main()
