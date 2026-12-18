"""Portable checks using synthetic support events and quaternion orientations."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from touchdown import measure, landing_bonus


def samples(rate):
    z = np.zeros((8, rate, 12, 24), 'f')
    z[..., 3] = 1.
    at = np.full(len(z), rate // 5)
    z[:, at[0]:, (4, 9), 13] = 1.
    return z, at


class Touchdown(unittest.TestCase):
    def test_contact_and_angles(self):
        for hz in (30, 120):
            z, at = samples(hz)
            i = at[0]
            # Rotate the boot about x on its first loaded sample only.
            z[1, i, 4, 3:5] = np.sqrt(.5)
            # Missing left foot, a delayed foot and short dual support.
            z[2, :, 9, 13] = 0.
            z[3, i:i + hz // 10, 9, 13] = 0.
            z[4, i + 1:, 9, 13] = 0.
            # A broadphase or speculative hit above the physical floor.
            z[5, :, (4, 9), 14:16] = .03
            # Yaw is free. This half-turn preserves both sole normals.
            z[6, :, 4, (3, 6)] = np.array([[0.], [1.]])
            # A slight forefoot landing can still settle over both soles.
            z[7, i:i + 2, 9, 3:5] = (np.cos(.31), np.sin(.31))
            z[7, i:i + 2, 9, 15] = .18
            m = measure(z, at, hz)
            np.testing.assert_allclose(m['boot_tilt_deg'][[0, 1, 2, 6, 7]],
                                       [0., 90., 180., 0., np.degrees(.62)], atol=.001)
            self.assertEqual(m['soles_ok'].tolist(),
                             [True, False, False, False, False, False, True, True])

    def test_late_rebound_and_truncation(self):
        for hz in (30, 120):
            z, at = samples(hz)
            i = hz * 3 // 4
            z[1, i:i + hz // 10, (4, 9), 13] = 0.
            z[2, i:i + 1, (4, 9), 13] = 0.
            at[3] = hz - 1
            z[4, :, 4, 15] = .16
            gap = int(np.ceil(.05 * hz))
            z[5, i:i + gap, (4, 9), 13] = 0.
            z[6, i:i + gap - 1, (4, 9), 13] = 0.
            z[7, :, (4, 9), 13] = 0.
            m = measure(z, at, hz)
            self.assertAlmostEqual(m['loss_of_support_s'][1], .10)
            self.assertEqual(m['soles_ok'].tolist(),
                             [True, False, True, False, False, False, True, False])

    def test_landing_bonus_requires_airborne_skill(self):
        z, at = samples(30)
        z[1, at[1], 9, 3:5] = np.sqrt(.5)
        z[2, 22:26, (4, 9), 13] = 0.
        m = measure(z, at, 30)
        stats = dict(rotation=np.full(8, 5.8), axis_turn=np.full(8, 5.8),
                     stable=np.ones(8, bool), feet=np.ones(8, bool),
                     height=np.full(8, .32))
        stats['axis_turn'][4] = 1.
        stats['rotation'][5] = 1.
        stats['height'][6] = .08
        stats['feet'][7] = False
        for phase in (0., .5, 1.):
            flip = landing_bonus(stats, m, 'flip', phase)
            jump = landing_bonus(stats, m, 'jump', phase)
            for bonus in (flip, jump):
                self.assertGreater(bonus[0], bonus[1])
                self.assertGreater(bonus[0], bonus[2])
                self.assertEqual(bonus[7], 0.)
                self.assertTrue(np.isfinite(bonus).all())
            self.assertEqual(flip[4], 0.)
            self.assertEqual(flip[5], 0.)
            self.assertEqual(jump[6], 0.)

    def test_invalid_landing(self):
        z, at = samples(120)
        for invalid in (at - 120, at + 120, at / 120, at[:1]):
            with self.assertRaises(ValueError):
                measure(z, invalid, 120)


if __name__ == '__main__':
    unittest.main()
