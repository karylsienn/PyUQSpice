import unittest
import warnings

import numpy as np
import openturns as ot
import pandas as pd

from pyuqspice.pystatemc.pcarchitects import ExperimentalDesigner, PCArchitect, PoorFitWarning


def variable(distribution, **parameters):
    return {"distribution": distribution, "parameters": parameters}


class InputDistributionTests(unittest.TestCase):

    def marginal(self, distribution, **parameters):
        designer = ExperimentalDesigner({"X": variable(distribution, **parameters)})
        return designer.distribution.getMarginal(0)

    def test_normal_var_is_a_variance(self):
        self.assertAlmostEqual(self.marginal("normal", mu=1, var=4).getStandardDeviation()[0], 2)

    def test_normal_sd_is_a_standard_deviation(self):
        self.assertAlmostEqual(self.marginal("normal", mu=1, sd=4).getStandardDeviation()[0], 4)

    def test_normal_needs_exactly_one_spread(self):
        for spread in ({}, {"sd": 2, "var": 4}):
            with self.subTest(spread), self.assertRaises(ValueError):
                self.marginal("normal", mu=1, **spread)

    def test_beta(self):
        self.assertAlmostEqual(self.marginal("beta", a=2, b=3).getMean()[0], 0.4)
        self.assertAlmostEqual(self.marginal("beta", a=2, b=3, min=10, max=20).getMean()[0], 14)

    def test_truncated_normal(self):
        marginal = self.marginal("truncatednormal", mu=100e-9, var=25e-18, min=95e-9, max=110e-9)
        self.assertEqual((marginal.getRange().getLowerBound()[0], marginal.getRange().getUpperBound()[0]), (95e-9, 110e-9))
        self.assertAlmostEqual(marginal.computeCDF(100e-9), 0.341345 / (0.341345 + 0.477250), places=5)

    def test_openturns_distributions(self):
        ot.RandomGenerator.SetSeed(0)
        for c in (ot.TruncatedNormal(100e-9, 5e-9, 90e-9, 110e-9), ot.LogNormal(np.log(100e-9), 0.05, 0),
                  ot.Distribution(ot.Triangular(90e-9, 100e-9, 110e-9)), ot.UserDefined([[90e-9], [100e-9], [110e-9]])):
            with self.subTest(c.getClassName()):
                architect = PCArchitect({"C": c, "R": variable("uniform", min=0.9, max=1.1)})
                x = architect.experimental_designer.get_lhs_design_pandas(100)
                y = pd.DataFrame({"y": np.log(x.C * 1e7) * x.R})
                architect.compute_pc_expansion(x, y)
                self.assertGreater(architect.get_fit_quality()["y"][0], 0.999)
                self.assertAlmostEqual(architect.get_mean()["y"][0], y["y"].mean(), delta=0.003)
                self.assertGreater(architect.get_total_sobol_indices()["C"]["y"][0], 0.9)

    def test_joint_distribution_is_not_a_variable(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            ExperimentalDesigner({"X": ot.Normal(2)})


class DependentInputTests(unittest.TestCase):

    def setUp(self):
        ot.RandomGenerator.SetSeed(0)
        correlation = ot.CorrelationMatrix(2)
        correlation[0, 1] = 0.8
        self.variables = {"X1": variable("normal", mu=10, sd=1), "X2": variable("normal", mu=20, sd=2)}
        self.architect = PCArchitect(self.variables, copula=ot.NormalCopula(correlation))
        self.x = self.architect.experimental_designer.get_lhs_design_pandas(1000)

    def test_design(self):
        self.assertEqual(list(self.x.columns), ["X1", "X2"])
        np.testing.assert_allclose(self.x.mean(), [10, 20], atol=0.1)
        np.testing.assert_allclose(self.x.std(), [1, 2], rtol=0.05)
        self.assertAlmostEqual(self.x.corr().iloc[0, 1], 0.8, delta=0.03)

    def test_analysis(self):
        self.architect.compute_pc_expansion(self.x, pd.DataFrame({"sum": self.x.X1 + self.x.X2}))
        self.assertAlmostEqual(self.architect.get_mean()["sum"][0], 30, delta=1e-6)
        interval = self.architect.get_confidence_interval(95)
        # The variance is 1 + 4 + 2 * 0.8 * 2, and would be 5 for independent inputs
        self.assertAlmostEqual(interval["upper"]["sum"][0] - interval["lower"]["sum"][0], 2 * 1.96 * 8.2 ** 0.5, delta=0.3)
        self.assertGreater(self.architect.get_fit_quality()["sum"][0], 0.999)
        with self.assertRaisesRegex(ValueError, "only defined for independent inputs"):
            self.architect.get_total_sobol_indices()
        with self.assertRaisesRegex(ValueError, "only defined for independent inputs"):
            PCArchitect(self.variables).get_total_sobol_indices(self.architect.pc_expansion)

    def test_wrong_copula(self):
        for copula in (ot.NormalCopula(3), ot.Normal(2)):
            with self.assertRaisesRegex(ValueError, "with 2 components"):
                ExperimentalDesigner(self.variables, copula)


class ExpansionNameTests(unittest.TestCase):

    def test_expansion_keeps_the_variable_names_and_mean(self):
        ot.RandomGenerator.SetSeed(0)
        architect = PCArchitect({"R": variable("uniform", min=1, max=3), "C": variable("normal", mu=5, sd=1)})
        x = architect.experimental_designer.get_lhs_design_pandas(100)
        outputs = pd.concat([pd.DataFrame({"time": t, "V": x.R * t, "I": x.C + x.R}) for t in (1.0, 2.0)])
        metamodel = architect.compute_pc_expansion(x, outputs)[0].getMetaModel()
        self.assertEqual(list(metamodel.getInputDescription()), ["R", "C"])
        self.assertEqual(list(metamodel.getOutputDescription()), ["V", "I"])
        mean = architect.get_mean()
        self.assertEqual(list(mean.columns), ["V", "I"])
        np.testing.assert_allclose(mean.to_numpy(), [[2, 7], [4, 7]], atol=1e-6)


class PolynomialChaosTests(unittest.TestCase):

    def setUp(self):
        ot.RandomGenerator.SetSeed(0)
        self.uniform = {name: variable("uniform", min=-1, max=1) for name in ("X1", "X2")}

    def fit(self, variables, function, n=200, **kwargs):
        architect = PCArchitect(variables, **kwargs)
        x = architect.experimental_designer.get_lhs_design_pandas(n)
        architect.compute_pc_expansion(x, pd.DataFrame({"V": function(x)}))
        return architect

    def test_interactions_are_found_by_default(self):
        # The product carries 1/4 of the variance, X1 alone the other 3/4.
        architect = self.fit(self.uniform, lambda x: x.X1 * x.X2 + x.X1)
        sobol = architect.get_total_sobol_indices()
        self.assertAlmostEqual(sobol["X1"]["V"][0], 1.0)
        self.assertAlmostEqual(sobol["X2"]["V"][0], 0.25)

    def test_q_can_drop_interactions(self):
        with self.assertWarns(PoorFitWarning):
            architect = self.fit(self.uniform, lambda x: x.X1 * x.X2 + x.X1, q=0.5)
        self.assertLess(architect.get_total_sobol_indices()["X2"]["V"][0], 0.05)

    def test_one_value_per_simulation(self):
        architect = self.fit(self.uniform, lambda x: 3 + x.X1)
        self.assertEqual(len(architect.pc_expansion), 1)
        self.assertAlmostEqual(architect.get_mean()["V"][0], 3)

    def stepped_outputs(self, x, steps):
        return pd.concat([pd.DataFrame({"frequency": f, "step": steps, "V": f + x.X1}) for f in (1.0, 2.0)])

    def check_stepped_fit(self, architect):
        mean = architect.get_mean()
        self.assertEqual(list(mean.columns), ["V"])
        np.testing.assert_allclose(mean["V"], [1, 2], atol=1e-3)
        np.testing.assert_allclose(architect.get_total_sobol_indices()["X1"]["V"], 1)

    def test_ascending_steps_match_the_input_rows(self):
        architect = PCArchitect(self.uniform)
        x = architect.experimental_designer.get_lhs_design_pandas(50)
        architect.compute_pc_expansion(x, self.stepped_outputs(x, np.arange(1, 51)))
        self.check_stepped_fit(architect)

    def test_shuffled_rows_are_matched_by_step(self):
        architect = PCArchitect(self.uniform)
        x = architect.experimental_designer.get_lhs_design_pandas(50)
        steps = np.arange(1, 51)
        y = self.stepped_outputs(x, steps)
        for seed in range(4):
            with self.subTest(seed=seed):
                architect.compute_pc_expansion(x.assign(step=steps).sample(frac=1, random_state=seed + 10),
                                               y.sample(frac=1, random_state=seed))
                self.check_stepped_fit(architect)

    def test_steps_that_cannot_be_matched_are_rejected(self):
        architect = PCArchitect(self.uniform)
        x = architect.experimental_designer.get_lhs_design_pandas(50)
        steps = np.arange(1, 51)
        y = self.stepped_outputs(x, steps)
        cases = {
            "descending steps": (x, self.stepped_outputs(x, steps[::-1])),
            "missing step": (x, y[y.step != 7]),
            "step missing at one frequency": (x, y[(y.step != 7) | (y.frequency != 1)]),
            "step repeated at one frequency": (x.assign(step=steps),
                                               y.assign(step=y.step.mask((y.step == 7) & (y.frequency == 1), 6))),
            "different steps": (x.assign(step=steps + 1), y),
            "duplicate step": (x.assign(step=1), y),
            "steps only in the inputs": (x.assign(step=steps), y.drop(columns="step")),
        }
        for name, (inputs, outputs) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                architect.compute_pc_expansion(inputs, outputs)

    def test_input_column_order_does_not_matter(self):
        architect = PCArchitect(self.uniform)
        x = architect.experimental_designer.get_lhs_design_pandas(50)
        architect.compute_pc_expansion(x[["X2", "X1"]], pd.DataFrame({"V": x.X1}))
        self.assertAlmostEqual(architect.get_total_sobol_indices()["X1"]["V"][0], 1)

    def test_confidence_interval_of_skewed_output(self):
        # X1**2 lies in [0, 1], with percentiles p**2.
        interval = self.fit(self.uniform, lambda x: x.X1 ** 2).get_confidence_interval(95)
        self.assertAlmostEqual(interval["lower"]["V"][0], 0.025 ** 2, delta=0.001)
        self.assertAlmostEqual(interval["upper"]["V"][0], 0.975 ** 2, delta=0.01)

    def test_confidence_level(self):
        architect = self.fit(self.uniform, lambda x: x.X1)
        for level in (90, "90", 50.0, 99.9):
            interval = architect.get_confidence_interval(level)
            # X1 is uniform on [-1, 1]
            self.assertAlmostEqual(interval["lower"]["V"][0], -float(level) / 100, delta=0.03)
            self.assertAlmostEqual(interval["upper"]["V"][0], float(level) / 100, delta=0.03)
        for level in (0, 100, -5, float("nan")):
            with self.subTest(level), self.assertRaisesRegex(ValueError, "between 0 and 100"):
                architect.get_confidence_interval(level)

    def test_confidence_interval_uses_the_inputs_of_the_expansion(self):
        fitted = self.fit({"X": variable("uniform", min=10, max=20)}, lambda x: x.X)
        interval = PCArchitect(self.uniform).get_confidence_interval(95, fitted.pc_expansion)
        self.assertAlmostEqual(interval["lower"]["V"][0], 10.25, delta=0.1)
        self.assertAlmostEqual(interval["upper"]["V"][0], 19.75, delta=0.1)


class FitQualityTests(unittest.TestCase):

    def setUp(self):
        ot.RandomGenerator.SetSeed(0)
        self.architect = PCArchitect({"L": variable("uniform", min=10.5e-9, max=19.5e-9),
                                      "C": variable("uniform", min=90e-9, max=110e-9)})
        self.x = self.architect.experimental_designer.get_lhs_design_pandas(100)

    def simulate(self, x, frequencies=(1e6, 4.11e6)):
        """Attenuation of a capacitor with ESR and ESL in dB. It has a sharp resonance near 4.11 MHz."""
        parts = []
        for f in frequencies:
            z = 0.02 + 2j * np.pi * f * x.L + 1 / (2j * np.pi * f * x.C)
            parts.append(pd.DataFrame({"frequency": f, "step": x.index + 1, "constant": 3.0,
                                       "A": -20 * np.log10(np.abs(2 * z / (2 * z + 50)))}))
        return pd.concat(parts)

    def random_inputs(self, n):
        return pd.DataFrame(np.asarray(self.architect.experimental_designer.distribution.getSample(n)), columns=["L", "C"])

    def test_poor_fit_is_found(self):
        with self.assertWarnsRegex(PoorFitWarning, "'A' at 1 of 2 points"):
            self.architect.compute_pc_expansion(self.x, self.simulate(self.x))
        state = ot.RandomGenerator.GetState().getIndex()
        quality = self.architect.get_fit_quality()
        self.assertEqual(ot.RandomGenerator.GetState().getIndex(), state)
        new = self.random_inputs(5000)
        actual = self.architect.validate(new, self.simulate(new))
        for q2 in (quality, actual):
            self.assertEqual(list(q2.columns), ["constant", "A"])
            self.assertTrue(q2["constant"].isna().all())
            self.assertGreater(q2["A"][0], 0.99)
            self.assertAlmostEqual(q2["A"][1], 0.79, delta=0.06)

    def test_selection_from_many_polynomials_is_not_judged_too_well(self):
        architect = PCArchitect({f"X{i}": variable("uniform", min=-1, max=1) for i in range(30)})
        x = architect.experimental_designer.get_lhs_design_pandas(60)
        noise = np.random.default_rng(1).normal(size=60)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PoorFitWarning)
            architect.compute_pc_expansion(x, pd.DataFrame({"noise": noise}), max_total_degree=2)
        self.assertLess(architect.get_fit_quality()["noise"][0], 0.1)

    def test_good_fit_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.architect.compute_pc_expansion(self.x, pd.DataFrame({"y": self.x.L * self.x.C, "constant": 0.0}))
        self.assertGreater(self.architect.get_fit_quality(5)["y"][0], 0.999)

    def test_wrong_arguments(self):
        for check in (self.architect.get_fit_quality, lambda: self.architect.validate(self.x, self.x)):
            with self.assertRaisesRegex(ValueError, "no Polynomial Chaos expansion"):
                check()
        outputs = self.simulate(self.x, (1e6, 2e6))
        self.architect.compute_pc_expansion(self.x, outputs)
        for n_folds in (1, 101):
            with self.assertRaisesRegex(ValueError, "number of folds"):
                self.architect.get_fit_quality(n_folds)
        for frequencies in ((1e6,), (1e6, 3e6)):
            with self.assertRaisesRegex(ValueError, "same time or frequency points"):
                self.architect.validate(self.x, self.simulate(self.x, frequencies))
        with self.assertRaisesRegex(ValueError, "outputs have to be"):
            self.architect.validate(self.x, outputs.rename(columns={"A": "B"}))


if __name__ == '__main__':
    unittest.main()
