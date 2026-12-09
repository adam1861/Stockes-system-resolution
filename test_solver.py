"""Small physical and state-consistency regression checks (standard-library runner)."""
import contextlib
import io
import unittest

import matplotlib
matplotlib.use('Agg')
import numpy as np
from resolution_rigide import solve_stokes_sections as rigid
from resolution_souple import solve_stokes_sections as compliant_flow
from resolution_souple import solve_stokes_souple_sections


class SolverChecks(unittest.TestCase):
    def test_planar_discrete_profile_and_conservation(self):
        for solve in (rigid, compliant_flow):
            p, u, v, _, hx, _, js, je, _, _ = solve(12., 2., .01, 4., 2., 16, 1., 8)
            hy = .25
            y = -1 + (np.arange(8)+.5)*hy
            expected = 2/(2*.01*(12-hx))*(((2-hy)/2)**2-y*y)
            np.testing.assert_allclose(u, np.broadcast_to(expected, u.shape), atol=1e-9)
            np.testing.assert_allclose(v, 0, atol=1e-9)
            np.testing.assert_allclose(np.diff(u, axis=0)/hx+np.diff(v, axis=1)/hy, 0, atol=1e-9)
            np.testing.assert_allclose(p[:, 3], np.linspace(4, 2, 16), atol=1e-9)

    def test_exhausted_iteration_returns_matching_geometry_and_fields(self):
        with contextlib.redirect_stdout(io.StringIO()):
            res = solve_stokes_souple_sections(
                .12, 12, 1., .5, 0., .02, .025, 24,
                Pext=.6, P1=.5, P2=.5, maxiter=1, tol=1e-12)
        self.assertFalse(res['converged'])
        self.assertEqual(res['iterations'], 1)
        actual = compliant_flow(.12, res['D_final'], 1., .5, 0., 12, .025, 24)
        for got, expected in zip((res['p'], res['u'], res['v']), actual[:3]):
            np.testing.assert_allclose(got, expected, atol=1e-12)
        np.testing.assert_allclose(res['y_top_final'], res['D_final']/2)


if __name__ == '__main__':
    unittest.main()
