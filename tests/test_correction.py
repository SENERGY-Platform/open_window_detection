"""
   Copyright 2026 InfAI (CC SES)

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

import tempfile
import unittest
from unittest import mock

import pandas as pd
from operator_lib.util import Correction

import main

BASE = pd.Timestamp("2026-03-31T12:00:00Z")


def at(minute: int):
    return BASE + pd.Timedelta(minutes=minute)


def point(minute: int, value: float):
    return {"timestamp": at(minute), "value": value}


class TestCorrection(unittest.TestCase):
    def setUp(self):
        self.operator = main.Operator()
        self.operator.sliding_window_temp = [point(0, 20.0), point(1, 21.0), point(2, 22.0)]
        self.operator.sliding_window_ah = [point(0, 8.0), point(1, 8.5), point(2, 9.0)]
        self.operator.latest_humidity = point(2, 50.0)

    def correct(self, data, minute, **kwargs):
        return self.operator.correct(data, None, "dev-1", at(minute), Correction(**kwargs))

    def temperatures(self):
        return [entry["value"] for entry in self.operator.sliding_window_temp]

    def test_a_corrected_temperature_is_replaced_in_the_window(self):
        self.assertIsNone(self.correct({"Temperature": 18.0}, 1, previous={"Temperature": 21.0}, source="meter-extractor/jobs/1"))
        self.assertEqual([20.0, 18.0, 22.0], self.temperatures())
        self.assertEqual(at(1), self.operator.sliding_window_temp[1]["timestamp"])

    def test_the_latest_humidity_is_replaced_if_it_is_the_corrected_point(self):
        self.correct({"Humidity": 40.0}, 2)
        self.assertEqual(point(2, 40.0), self.operator.latest_humidity)

    def test_an_older_humidity_is_ignored(self):
        self.correct({"Humidity": 40.0}, 1)
        self.assertEqual(point(2, 50.0), self.operator.latest_humidity)

    def test_a_message_with_both_inputs_corrects_both(self):
        self.correct({"Temperature": 25.0, "Humidity": 45.0}, 2)
        self.assertEqual([20.0, 21.0, 25.0], self.temperatures())
        self.assertEqual(45.0, self.operator.latest_humidity["value"])

    def test_a_deleted_point_is_removed_from_the_temperature_window(self):
        self.assertIsNone(self.correct(None, 1, deletion=True))
        self.assertEqual([20.0, 22.0], self.temperatures())

    def test_a_deleted_humidity_stays_as_the_reading_before_is_not_held(self):
        self.correct(None, 2, deletion=True)
        self.assertEqual(point(2, 50.0), self.operator.latest_humidity)

    def test_a_point_that_left_the_window_is_ignored(self):
        self.correct({"Temperature": 1.0}, -90)
        self.correct(None, 30, deletion=True)
        self.assertEqual([20.0, 21.0, 22.0], self.temperatures())

    def test_a_value_outside_its_range_is_ignored(self):
        self.correct({"Temperature": "warm", "Humidity": 140.0}, 2)
        self.assertEqual([20.0, 21.0, 22.0], self.temperatures())
        self.assertEqual(50.0, self.operator.latest_humidity["value"])

    def test_the_derived_absolute_humidity_window_and_the_state_stay(self):
        self.operator.window_open = False
        self.operator.window_closing_times = []
        self.correct({"Temperature": 10.0, "Humidity": 10.0}, 2)
        self.assertEqual([8.0, 8.5, 9.0], [entry["value"] for entry in self.operator.sliding_window_ah])
        self.assertFalse(self.operator.window_open)
        self.assertEqual([], self.operator.window_closing_times)

    def test_a_naive_record_time_is_read_as_utc(self):
        self.operator.correct({"Temperature": 5.0}, None, "dev-1", at(1).tz_localize(None), Correction())
        self.assertEqual([20.0, 5.0, 22.0], self.temperatures())

    def test_run_still_extends_the_window_after_a_correction(self):
        with tempfile.TemporaryDirectory() as path:
            operator = main.Operator()
            operator.init(kafka_consumer=None, kafka_producer=mock.MagicMock(), filter_handler=None,
                          output_topic="out", pipeline_id="p", operator_id="o",
                          config=main.CustomConfig({"data_path": path}))
            operator.sliding_window_temp = [point(0, 20.0)]
            operator.correct({"Temperature": 18.0}, None, "dev-1", at(0), Correction())
            operator.run({"Temperature": 19.0}, None, "dev-1", at(1))
            self.assertEqual([18.0, 19.0], [entry["value"] for entry in operator.sliding_window_temp])


if __name__ == '__main__':
    unittest.main()
