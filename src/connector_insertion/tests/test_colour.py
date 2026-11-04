import unittest
import numpy as np
from connector_insertion.colour import connector_colours, diversify, tint_and_jitter
from connector_insertion.config import ConnectorInsertionConfig as C
from connector_insertion.insert import plan_connector_insertion
from .helpers import make_asset, make_harness, make_library


def _colors(n=500, seed=0):
    rs = np.random.RandomState(seed)
    return rs.randint(10, 80, (n, 3)).astype(np.uint8), np.linspace(-0.5, 0.5, n)


class TestDiversify(unittest.TestCase):
    def test_knobs_off_equals_tint_and_jitter(self):
        col, ax = _colors()
        wire = np.array([90.0, 100.0, 120.0])
        u = np.array([0.1, 0.2, 0.3, 0.4])
        cfg = C(wire_tint=0.4, asset_color_jitter=0.2)
        out, name = connector_colours(col, ax, wire, cfg, u, np.full(8, 0.5))
        np.testing.assert_array_equal(out, tint_and_jitter(col, wire, 0.4, 0.2, u))
        self.assertEqual(name, "native")

    def test_variant_selection_by_first_uniform(self):
        col, ax = _colors()
        u = np.full(8, 0.5)
        names = []
        for u0 in (0.05, 0.25, 0.45, 0.95):
            u[0] = u0
            names.append(diversify(col.astype(float), ax, 0.1, 0.2, 0.3, 0.0, 0.0, u)[1])
        self.assertEqual(names, ["light", "metal", "coloured", "native"])

    def test_light_is_bright_and_metal_end_is_brighter(self):
        col, ax = _colors()
        u = np.full(8, 0.5); u[0] = 0.0
        light, _ = diversify(col.astype(float), ax, 1.0, 0.0, 0.0, 0.0, 0.0, u)
        self.assertGreater(light.mean(), 150)
        u[0] = 0.0
        metal, _ = diversify(col.astype(float), ax, 0.0, 1.0, 0.0, 0.0, 0.0, u)
        self.assertGreater(metal[ax > 0.3].mean(), metal[ax < -0.3].mean() + 40)

    def test_coloured_has_chroma_and_hue_rotation_keeps_grey(self):
        col, ax = _colors()
        u = np.full(8, 0.3); u[0] = 0.0
        c, _ = diversify(col.astype(float), ax, 0.0, 0.0, 1.0, 0.0, 0.0, u)
        self.assertGreater((c.max(1) - c.min(1)).mean(), 20)
        grey = np.full((10, 3), 120.0)
        u2 = np.full(8, 0.9)
        r, _ = diversify(grey, None, 0, 0, 0, 90.0, 0.0, u2)
        np.testing.assert_allclose(r, grey, atol=1e-6)

    def test_hue_rotation_changes_chroma_direction(self):
        c = np.array([[40.0, 60.0, 200.0]] * 5)
        u = np.full(8, 1.0)
        r, _ = diversify(c, None, 0, 0, 0, 120.0, 0.0, u)
        self.assertFalse(np.allclose(r, c))


class TestPlanWithVariants(unittest.TestCase):
    def setUp(self):
        self.pcl, self.seg = make_harness()
        self.rgb = np.full((len(self.pcl), 3), 90, np.uint8)
        self.lib = make_library(make_asset("a"))

    def plan(self, **kw):
        return plan_connector_insertion(self.pcl, self.seg, self.rgb, C(enabled=True, **kw),
                                        np.random.RandomState(5), self.lib)

    def test_geometry_unchanged_and_colours_differ(self):
        a = self.plan()
        b = self.plan(light_variant_prob=1.0, hue_jitter_deg=30, sat_jitter=0.3)
        np.testing.assert_array_equal(a.extra_pts, b.extra_pts)
        self.assertFalse(np.array_equal(a.extra_rgb, b.extra_rgb))
        self.assertEqual(b.report["slots"][0]["colour_variant"], "light")

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            C(light_variant_prob=0.6, metal_variant_prob=0.6)
        with self.assertRaises(ValueError):
            C(sat_jitter=1.0)


if __name__ == "__main__":
    unittest.main()
