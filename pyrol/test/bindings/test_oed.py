import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import weakref

from pyrol import Objective, ParameterList, Solver, getCout, oed
from pyrol.pyrol.ROL import StdVector_double_double_t as StdVector
from pyrol.unsupported import BatchManager, UserInputGenerator

from helpers import parameters


class SlopeModel(Objective):
    """Response theta * x for a single unknown slope."""

    def setParameter(self, point):
        self.x = point[0]

    def value(self, theta, tol):
        return self.x * theta.getVector()[0]

    def gradient(self, g, theta, tol):
        g.setScalar(self.x)


class TestOED(unittest.TestCase):
    def test_d_optimal_slope_design(self):
        params = parameters("Spectral Gradient")
        params["OED"] = ParameterList()
        params["OED"]["Optimality Type"] = "D"
        with TemporaryDirectory() as directory:
            points = Path(directory) / "points.txt"
            weights = Path(directory) / "weights.txt"
            points.write_text("1\n2\n")
            weights.write_text("0.5\n0.5\n")
            sampler = UserInputGenerator(str(points), str(weights), 2, 1, BatchManager())

        model = SlopeModel()
        reference = weakref.ref(model)
        factory = oed.Factory(model, sampler, StdVector(1, 1.0), oed.StdMomentOperator(), params)
        problem = factory.get(params)
        design = factory.getDesign()
        problem.setProjectionAlgorithm(params)
        problem.finalize()
        solver = Solver(problem, params)
        del factory, problem, model, sampler
        gc.collect()
        self.assertIsNotNone(reference())
        solver.solve(getCout())

        # Information is w1 + 4*w2. All mass should move to the second point.
        result = StdVector(2)
        result.set(design)
        self.assertAlmostEqual(result.getVector()[0], 0.0, places=6)
        self.assertAlmostEqual(result.getVector()[1], 1.0, places=6)

        del solver
        gc.collect()
        self.assertIsNone(reference())


if __name__ == "__main__":
    unittest.main()
