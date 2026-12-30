from __future__ import annotations

import warnings

import openturns as ot
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

DISTR_KEY = 'distribution'
PARAM_KEY = 'parameters'


def _standard_deviation(p: dict) -> float:
    if ('sd' in p) == ('var' in p):
        raise ValueError("Give a normal variable either 'sd' (standard deviation) or 'var' (variance).")
    return p['sd'] if 'sd' in p else p['var'] ** 0.5


def _normal(p: dict) -> ot.Normal:
    return ot.Normal(p['mu'], _standard_deviation(p))


def _truncated_normal(p: dict) -> ot.TruncatedNormal:
    return ot.TruncatedNormal(p['mu'], _standard_deviation(p), p['min'], p['max'])


def _beta(p: dict) -> ot.Beta:
    # 'a' and 'b' are the shape parameters; the variable lies between 'min' and 'max'.
    return ot.Beta(p['a'], p['b'], p.get('min', 0.0), p.get('max', 1.0))


# To support another distribution, add a function that builds it from its parameters.
DISTRIBUTION_BUILDERS = {
    'NORMAL': _normal,
    'TRUNCATEDNORMAL': _truncated_normal,
    'UNIFORM': lambda p: ot.Uniform(p['min'], p['max']),
    'BETA': _beta,
    'GAMMA': lambda p: ot.Gamma(p['alpha'], p['beta']),
}
ACCEPTED_DISTRIBUTIONS = list(DISTRIBUTION_BUILDERS)


class PoorFitWarning(UserWarning):
    """A Polynomial Chaos Expansion does not describe the simulations well."""


def _q2(errors: np.ndarray, outputs: np.ndarray) -> np.ndarray:
    """Share of the variance of each output that is predicted, or NaN for an output that does not vary."""
    variance = outputs.var(axis=0)
    varies = variance > (1e-9 * np.abs(outputs).max(axis=0)) ** 2
    return np.where(varies, 1 - np.mean(errors ** 2, axis=0) / np.where(varies, variance, 1), np.nan)


class ExperimentalDesigner:
    """
    Builds the joint input distribution and samples it.

    `variables` maps each name to a one-dimensional distribution of OpenTURNS, such as `ot.Triangular(9, 10, 11)`,
    or to `{'distribution': name, 'parameters': {...}}`, with these parameters:

    * normal: `mu`, and either `sd` (standard deviation) or `var` (variance)
    * truncatednormal: the same, and the bounds `min` and `max`. `mu` and `sd` are those before the truncation.
    * uniform: `min`, `max`
    * beta: shapes `a`, `b`, and optionally the bounds `min` (default 0) and `max` (default 1)
    * gamma: shape `alpha`, rate `beta`

    The variables are independent, unless a `copula` of OpenTURNS describes how they depend on each other,
    for example `ot.NormalCopula(correlation_matrix)`. Its components have the order of the `variables`.
    """

    def __init__(self, variables: dict, copula: ot.Distribution | None = None):
        self.variables = {k: self._recognize_distributions(v) for k, v in variables.items()}
        distribution_class = getattr(ot, 'ComposedDistribution', None) or ot.JointDistribution
        marginals = list(self.variables.values())
        if copula is None:
            self.distribution = distribution_class(marginals)
        else:
            if not copula.isCopula() or copula.getDimension() != len(marginals):
                raise ValueError(f"`copula` has to be a copula of OpenTURNS with {len(marginals)} components, "
                                 "one for each variable.")
            self.distribution = distribution_class(marginals, copula)
        self.distribution.setDescription([k for k in self.variables.keys()])
        self.input_dimension = self.distribution.getDimension()

    def get_lhs_design_numpy(self, sample_size: int):
        design = self._get_lhs_design(sample_size)
        return np.asarray(design)

    def get_lhs_design_pandas(self, sample_size: int):
        design = self._get_lhs_design(sample_size)
        return pd.DataFrame(np.asarray(design), columns=self.variables.keys())

    def _get_lhs_design(self, sample_size: int):
        if self.distribution.hasIndependentCopula():
            return ot.LHSExperiment(self.distribution, sample_size).generate()
        # OpenTURNS has no such design for dependent variables, so one for independent variables is transformed.
        independent = ot.Normal(self.input_dimension)
        transformation = ot.DistributionTransformation(independent, self.distribution)
        samples = transformation(ot.LHSExperiment(independent, sample_size).generate())
        samples.setDescription(self.distribution.getDescription())
        return samples

    @staticmethod
    def _recognize_distributions(var: dict | ot.Distribution):
        if isinstance(var, (ot.Distribution, ot.DistributionImplementation)):
            if var.getDimension() != 1:
                raise ValueError("The distribution of a variable has to be one-dimensional. "
                                 "Use `copula` for variables that depend on each other.")
            return var
        build = DISTRIBUTION_BUILDERS.get(var[DISTR_KEY].upper())
        if build is None:
            raise ValueError(f"The only accepted distributions are: {', '.join(ACCEPTED_DISTRIBUTIONS)}.")
        return build(var[PARAM_KEY])


class PCArchitect:
    """
    Fits Polynomial Chaos Expansions.

    `variables` and `copula` are described in `ExperimentalDesigner`. `q` (0 < q <= 1) controls how many interaction terms
    are kept: 1 keeps every term up to the maximum total degree, and smaller values drop interactions first.
    At the default degree of 3, q = 0.75 keeps all pairwise products and q = 0.5 keeps no interactions.
    """

    # `compute_pc_expansion` warns if the Q2 of an expansion is below this limit
    WARN_BELOW_Q2 = 0.9

    def __init__(self, variables: dict, q: float = 0.75, copula: ot.Distribution | None = None):
        self.pc_expansion = None
        self._max_total_degree = None
        self._points = None  # The times or frequencies of the expansions
        self.experimental_designer = ExperimentalDesigner(variables, copula)
        self.input_dimension = self.experimental_designer.input_dimension

        poly_coll = ot.PolynomialFamilyCollection(self.input_dimension)
        for i in range(self.input_dimension):
            marginal = self.experimental_designer.distribution.getMarginal(i)
            poly_coll[i] = ot.StandardDistributionPolynomialFactory(marginal)

        enumerate_function = ot.HyperbolicAnisotropicEnumerateFunction(self.input_dimension, q)
        self.multivariate_basis = ot.OrthogonalProductPolynomialFactory(
            poly_coll, enumerate_function
        )

    def get_mean(self, pc_expansion: Tuple[ot.metamodel.FunctionalChaosResult] = None) -> pd.DataFrame:
        # Without an argument, use the last expansions that were computed.
        expansions = pc_expansion or self.pc_expansion
        if not expansions:
            raise ValueError("There is no Polynomial Chaos expansion to compute the mean.")
        return pd.DataFrame([self._mean_by_output(result) for result in expansions])

    @staticmethod
    def _mean_by_output(result: ot.FunctionalChaosResult) -> Dict[str, float]:
        names = result.getOutputSample().getDescription()
        return dict(zip(map(str, names), ot.FunctionalChaosRandomVector(result).getMean()))

    def get_confidence_interval(self,
                                level: str | int | float = '95',
                                pc_expansion: Tuple[ot.metamodel.FunctionalChaosResult] | None = None,
                                n_samples: int = 10000) -> Dict[str, pd.DataFrame]:
        """
        Returns the central interval that holds `level` percent of the outputs.

        Any `level` between 0 and 100 is possible. The lower bound for 90 is the 5 % point, the upper one the 95 % point.

        The bounds are percentiles of `n_samples` evaluations of each expansion, so they also hold for
        skewed outputs. Every expansion is evaluated on the same input samples.
        """
        if not pc_expansion and not self.pc_expansion:
            raise ValueError("There is no Polynomial Chaos expansion to computer the confidence intervals.")
        elif pc_expansion:
            return PCArchitect._get_confidence_interval(pc_expansion, float(level), n_samples)
        else:
            return PCArchitect._get_confidence_interval(self.pc_expansion, float(level), n_samples)

    @staticmethod
    def _get_confidence_interval(pc_expansion: Tuple[ot.metamodel.FunctionalChaosResult],
                                 level: float,
                                 n_samples: int) -> Dict[str, pd.DataFrame]:
        if not 0 < level < 100:
            raise ValueError(f"The confidence level is in percent and must be between 0 and 100, but it is {level:g}.")
        tail = (100.0 - level) / 2
        # The expansions may come from another architect, so use the inputs they were fitted for.
        samples = pc_expansion[0].getDistribution().getSample(n_samples)
        bounds = np.asarray([np.percentile(np.asarray(pc.getMetaModel()(samples)), [tail, 100.0 - tail], axis=0)
                             for pc in pc_expansion])
        output_description = [str(name) for name in pc_expansion[0].getMetaModel().getOutputDescription()]
        return {
            "lower": pd.DataFrame(bounds[:, 0], columns=output_description),
            "upper": pd.DataFrame(bounds[:, 1], columns=output_description)
        }

    def get_fit_quality(self, n_folds: int = 10) -> pd.DataFrame:
        """
        Estimates how well the last expansions predict new simulations, without running any.

        The samples are split into `n_folds` groups. Each group is predicted by an expansion that is fitted to the
        other groups, so this takes about `n_folds` times as long as `compute_pc_expansion`.

        Returns the Q2 of each output (columns) at each time or frequency point (rows), as `get_mean` does.
        It is the share of the variance that is predicted: 1 is a perfect fit, and at 0 or below the
        expansion is no better than the mean. It is NaN where the output does not vary.
        """
        if not self.pc_expansion:
            raise ValueError("There is no Polynomial Chaos expansion to check.")
        inputs = np.asarray(self.pc_expansion[0].getInputSample())
        if not 2 <= n_folds <= len(inputs):
            raise ValueError(f"The number of folds must be between 2 and the number of samples, {len(inputs)}.")
        # Own random numbers, so that the seed of OpenTURNS is not disturbed
        fold = np.random.default_rng(0).permutation(len(inputs)) % n_folds
        rows = []
        for result in self.pc_expansion:
            outputs = np.asarray(result.getOutputSample())
            names = self._output_names(result)
            errors = np.empty_like(outputs)
            for i in range(n_folds):
                left_out = fold == i
                partial = self._compute_pc_expansion(inputs[~left_out], outputs[~left_out], names,
                                                     self._max_total_degree)
                errors[left_out] = np.asarray(partial.getMetaModel()(inputs[left_out])) - outputs[left_out]
            rows.append(_q2(errors, outputs))
        return pd.DataFrame(rows, columns=names)

    def validate(self, input_samples: pd.DataFrame, output_samples: pd.DataFrame) -> pd.DataFrame:
        """
        Compares the last expansions with simulations that were not used for the fit.

        The samples have the same format as in `compute_pc_expansion`, with the same time or frequency points.
        They should be drawn from the distribution of the inputs. Returns the Q2 as `get_fit_quality` does.
        """
        if not self.pc_expansion:
            raise ValueError("There is no Polynomial Chaos expansion to check.")
        input_samples, points, parts = self._align_samples(input_samples, output_samples)
        names = self._output_names(self.pc_expansion[0])
        if set(parts[0].columns) != set(names):
            raise ValueError(f"The outputs have to be the ones of the expansion: {', '.join(names)}.")
        if ((points is None) != (self._points is None) or len(parts) != len(self.pc_expansion)
                or points is not None and not np.allclose(points, self._points, rtol=1e-6, atol=0)):
            raise ValueError("The samples have to be at the same time or frequency points as the expansion.")
        rows = []
        for result, part in zip(self.pc_expansion, parts):
            outputs = part[list(names)].to_numpy()
            rows.append(_q2(np.asarray(result.getMetaModel()(input_samples.to_numpy())) - outputs, outputs))
        return pd.DataFrame(rows, columns=names)

    @staticmethod
    def _output_names(result: ot.FunctionalChaosResult) -> Tuple[str, ...]:
        return tuple(map(str, result.getOutputSample().getDescription()))

    @staticmethod
    def _leave_one_out_q2(result: ot.FunctionalChaosResult) -> np.ndarray:
        """
        Q2 of each output, if every sample is predicted from the others with the same polynomials.

        This needs no further fits. It is too optimistic when the polynomials were selected from many,
        because the selection has seen all samples. `get_fit_quality` repeats the selection as well.
        """
        outputs = np.asarray(result.getOutputSample())
        inputs = result.getTransformation()(result.getInputSample())
        polynomials = np.column_stack([np.asarray(p(inputs))[:, 0] for p in result.getReducedBasis()])
        coefficients = np.asarray(result.getCoefficients())
        errors = np.empty_like(outputs)
        for i in range(outputs.shape[1]):
            basis = np.linalg.qr(polynomials[:, coefficients[:, i] != 0])[0]
            residuals = outputs[:, i] - basis @ (basis.T @ outputs[:, i])
            errors[:, i] = residuals / np.maximum(1 - (basis ** 2).sum(axis=1), 1e-12)
        return _q2(errors, outputs)

    def _warn_about_poor_fits(self):
        quality = pd.DataFrame([self._leave_one_out_q2(result) for result in self.pc_expansion],
                               columns=self._output_names(self.pc_expansion[0]))
        poor = quality[quality < self.WARN_BELOW_Q2]
        messages = [f"{name!r}" + (f" at {column.count()} of {len(column)} points" if len(column) > 1 else "")
                    + f" (lowest Q2: {column.min():.2f})" for name, column in poor.items() if column.count()]
        if messages:
            warnings.warn(f"The Polynomial Chaos fit is poor for {', '.join(messages)}. Its mean, intervals and Sobol "
                          "indices can be wrong. More samples or another `max_total_degree` can help. "
                          "Check it with `get_fit_quality`.", PoorFitWarning, stacklevel=3)

    def get_total_sobol_indices(self,
                                pc_expansion: Tuple[ot.metamodel.FunctionalChaosResult] | None = None
                                ) -> Dict[str, pd.DataFrame]:
        """
        Creates and returns the total sobol indices for the Polynomial Chaos Expansion.

        Parameters
        ----------
        pc_expansion : Tuple[openturns.FunctionalChaosResult]
            the tuple of polynomial chaos expansions as returned by `compute_pc_expansion`

        Returns
        -------
        Dict[pandas.DataFrame]
            a dictionary of dataframes consisting the total sobol indices

        In case the pc_expansion is not given, the function uses internal pc_expansion of the PCArchitect instance.
        The format of the returning dictionary is as follows: `{input_var1: DataFrame, input_var2: DataFrame etc.}`
        The rows of the single dataframes correspond to the x-axis and the columns represent the output variables.

        Raises a ValueError if the inputs depend on each other, because the influence of one of them
        can then not be separated from the others.
        """
        if not pc_expansion and not self.pc_expansion:
            raise ValueError("There is no Polynomial Chaos expansions to compute the Sobol indices.")
        pc_expansion = pc_expansion or self.pc_expansion
        if not pc_expansion[0].getDistribution().hasIndependentCopula():
            raise ValueError("Sobol indices are only defined for independent inputs, but these depend on each other. "
                             "The mean and the confidence intervals are still valid.")
        sobol_indices = [ot.FunctionalChaosSobolIndices(pc) for pc in pc_expansion]
        metamodel_0 = sobol_indices[0].getFunctionalChaosResult().getMetaModel()
        # Get the dimensions
        input_dimension = metamodel_0.getInputDimension()
        output_dimension = metamodel_0.getOutputDimension()
        # Get the names
        input_description = tuple(str(name) for name in metamodel_0.getInputDescription())
        output_description = tuple(str(name) for name in metamodel_0.getOutputDescription())
        # Get the total Sobol indices.
        total_sobol_indices = np.asarray([
            [[s.getSobolTotalIndex(var_no, marginal_no) for marginal_no in range(output_dimension)]
             for s in sobol_indices]
            for var_no in range(input_dimension)])
        return {
            k: pd.DataFrame(total_sobol_indices[i],
                            columns=output_description) for k, i in zip(
                input_description, range(input_dimension))
        }

    def compute_pc_expansion(self,
                             input_samples: pd.DataFrame,
                             output_samples: pd.DataFrame,
                             max_total_degree=3
                             ) -> Tuple[ot.metamodel.FunctionalChaosResult]:
        """
        Computes the (default) Polynomial Chaos Expansion.

        Parameters
        ----------
            * input_samples : DataFrame
                the dataframe of the input samples, with rows indicating "steps"
            * output_samples : DataFrame
                the dataframe of the output samples
            * max_total_degree : int
                the maximum total degree of the expansion

        Raises
        ------
            ValueError
                when the column names of the `input_samples` are not the same as the names of the `variables`

        In case neither column "frequency" not "time" is  present in the `output_samples`,
        number of rows in both `output_samples` and `input_samples` are assumed to be equal.
        Each row of the input samples is one simulation. Without a column "step", the rows of the output samples
        have to be in the same order. If the output samples have a column "step", it is not modelled as an output:

        * with a column "step" in the input samples as well, the rows are matched by step number;
        * otherwise the steps have to appear in ascending order, matching the input rows from top to bottom.

        In both cases the results are ordered by time or frequency.

        Returns one expansion per time or frequency point, or a tuple with a single expansion when there is
        neither a "time" nor a "frequency" column.

        Warns with a `PoorFitWarning` if a quick estimate of the fit quality is low, see `get_fit_quality`.
        """
        input_samples, points, parts = self._align_samples(input_samples, output_samples)
        self.pc_expansion = tuple(self._compute_pc_expansion(input_samples=np.asarray(input_samples),
                                                             output_samples=np.asarray(part),
                                                             output_description=tuple(part.columns),
                                                             max_total_degree=max_total_degree)
                                  for part in parts)
        self._points, self._max_total_degree = points, max_total_degree
        self._warn_about_poor_fits()
        return self.pc_expansion

    def _align_samples(self, input_samples: pd.DataFrame, output_samples: pd.DataFrame
                       ) -> Tuple[pd.DataFrame, np.ndarray | None, List[pd.DataFrame]]:
        """
        Checks the samples and brings them into the same order.

        Returns the input samples, the time or frequency points (None if there are none),
        and the output samples at each of these points.
        """
        input_columns_ed = set(self.experimental_designer.variables.keys())
        if 'step' in input_samples.columns and 'step' not in input_columns_ed:
            input_steps = input_samples['step']
            input_samples = input_samples.drop(columns='step')
        else:
            input_steps = None
        input_columns = set(input_samples.columns)
        if len(input_columns - input_columns_ed) > 0 or len(input_columns_ed - input_columns) > 0:
            raise ValueError("Check your input columns.")
        input_samples = input_samples[list(self.experimental_designer.variables.keys())]
        if 'step' in output_samples.columns:
            input_samples = self._match_steps(input_samples, input_steps, output_samples['step'])
            sort_columns = ['step'] + [name for name in ('time', 'frequency') if name in output_samples.columns]
            # Every time or frequency point needs each step exactly once.
            n_points = output_samples[sort_columns[1]].nunique() if len(sort_columns) > 1 else 1
            if output_samples.duplicated(sort_columns).any() or len(output_samples) != n_points * len(input_samples):
                raise ValueError("Every step has to appear exactly once at each time or frequency point. "
                                 "Interpolate transient results to common time points first.")
            output_samples = output_samples.sort_values(sort_columns, kind='stable').drop(columns='step')
        elif input_steps is not None:
            raise ValueError("The input samples have a column 'step', but the output samples do not.")
        # Check if time or frequency is present in the columns, in case there is set it as index.
        output_columns = output_samples.columns
        if 'time' in output_columns and 'frequency' in output_columns:
            # Only one is allowed.
            raise ValueError("Either 'time' or 'frequency' is allowed, not both.")
        elif 'time' in output_columns or 'frequency' in output_columns:
            x_name = 'time' if 'time' in output_columns else 'frequency'
            output_samples = output_samples.set_index(x_name)
            points = output_samples.index.unique()
            return input_samples, points.to_numpy(), [output_samples.loc[[x]] for x in points]
        else:
            # One value per simulation, e.g. from .meas statements.
            return input_samples, None, [output_samples]

    @staticmethod
    def _match_steps(input_samples: pd.DataFrame,
                     input_steps: pd.Series | None,
                     output_steps: pd.Series) -> pd.DataFrame:
        """Returns the input samples in ascending order of the steps in the output samples."""
        steps = output_steps.unique()
        if input_steps is None:
            if (np.diff(steps) < 0).any():
                raise ValueError("The steps of the output samples are not in ascending order. "
                                 "Add a column 'step' to the input samples to match them.")
            if len(steps) != len(input_samples):
                raise ValueError(f"There are {len(input_samples)} input samples, but {len(steps)} output steps.")
            return input_samples
        if input_steps.duplicated().any() or set(input_steps) != set(steps):
            raise ValueError("The input and output samples have to contain the same steps, once per input sample.")
        return input_samples.iloc[np.argsort(input_steps.to_numpy(), kind='stable')]

    def _compute_pc_expansion(self,
                              input_samples: np.array,
                              output_samples: np.array,
                              output_description: Tuple[str],
                              max_total_degree: int
                              ) -> ot.FunctionalChaosResult:
        # OpenTURNS copies the names from the samples to the expansion and its metamodel.
        input_samples = ot.Sample(input_samples)
        input_samples.setDescription(self.experimental_designer.distribution.getDescription())
        output_samples = ot.Sample(output_samples)
        output_samples.setDescription(output_description)

        selection_algorithm = ot.LeastSquaresMetaModelSelectionFactory()
        least_squares = ot.LeastSquaresStrategy(input_samples,
                                                output_samples,
                                                selection_algorithm)
        enumerate_function = self.multivariate_basis.getEnumerateFunction()
        degree = enumerate_function.getStrataCumulatedCardinal(max_total_degree)
        basis_strategy = ot.FixedStrategy(self.multivariate_basis, degree)
        pc_algo = ot.FunctionalChaosAlgorithm(input_samples,
                                              output_samples,
                                              self.experimental_designer.distribution,
                                              basis_strategy,
                                              least_squares)
        pc_algo.run()
        return pc_algo.getResult()
