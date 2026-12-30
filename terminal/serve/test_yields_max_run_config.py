"""Offline tests for design-origin X26 part 2 (#10814): `"yields_max"` in the run config.

No process, socket, localhost bind or GPU: config resolution plus real generate_batched
decision helpers over the in-memory stub from test_yields_max_config.
"""

import threading
import unittest

from serve.server import StrataEngine, _apply_yields_max_config, _yields_max_config
from serve.test_yields_max_config import StubEngine, _StopControl


class YieldsMaxConfigTest(unittest.TestCase):
    def test_absent_or_null_keeps_env_default(self):
        for cfg in ({}, {"yields_max": None}, {"other": 4}, None):
            with self.subTest(cfg=cfg):
                self.assertEqual(_yields_max_config(cfg, env_default=2), 2)
                self.assertEqual(_yields_max_config(cfg, env_default=0), 0)
                self.assertEqual(_yields_max_config(cfg, env_default=4), 4)

    def test_whole_non_negative_values(self):
        for value in (0, 1, 2, 4, 17):
            with self.subTest(value=value):
                self.assertEqual(_yields_max_config({"yields_max": value}, env_default=2), value)

    def test_bad_values_are_refused(self):
        for value in (True, False, -1, -99, 2.5, "2", "", " 3 ", [], {}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _yields_max_config({"yields_max": value})

    def test_apply_sets_handler_class_only_when_config_names_cap(self):
        class Handler:
            YIELDS_MAX = 2

        self.assertEqual(_apply_yields_max_config({}, Handler, env_default=2), 2)
        self.assertEqual(Handler.YIELDS_MAX, 2, 'an unnamed config keeps the env default')
        self.assertEqual(_apply_yields_max_config({"yields_max": 0}, Handler, env_default=3), 0)
        self.assertEqual(Handler.YIELDS_MAX, 0)
        self.assertEqual(_apply_yields_max_config({"yields_max": 4}, Handler, env_default=0), 4)
        self.assertEqual(Handler.YIELDS_MAX, 4)
        with self.assertRaises(ValueError):
            _apply_yields_max_config({"yields_max": "4"}, Handler)
        self.assertEqual(Handler.YIELDS_MAX, 4, 'a bad config does not mutate the handler')

    def test_real_generate_batched_honours_config_applied_cap(self):
        class Handler:
            YIELDS_MAX = 2

        for cfg, want_cap, want_byields in (({"yields_max": 0}, 0, 0), ({"yields_max": 2}, 2, 1)):
            with self.subTest(cfg=cfg):
                self.assertEqual(_apply_yields_max_config(cfg, Handler), want_cap)
                e = StubEngine(yields_max=Handler.YIELDS_MAX)
                cancel = threading.Event()
                with self.assertRaises(_StopControl):
                    list(StrataEngine.generate_batched(e, [7] * 32768, 1, {}, cancel))
                self.assertEqual([x for x in e.sent if x.startswith("BYIELD ")],
                                 ["BYIELD 0"] * want_byields)


if __name__ == "__main__":
    unittest.main()
