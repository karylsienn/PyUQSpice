from __future__ import annotations

import openturns as ot
import pandas as pd
import numpy as np
from typing import Tuple, Dict

DISTR_KEY = 'distribution'
PARAM_KEY = 'parameters'


def _normal(p: dict) -> ot.Normal:
    if ('sd' in p) == ('var' in p):
        raise ValueError("Give a normal variable either 'sd' (standard deviation) or 'var' (variance).")
    return ot.Normal(p['mu'], p['sd'] if 'sd' in p else p['var'] ** 0.5)


def _beta(p: dict) -> ot.Beta:
    # 'a' and 'b' are the shape parameters; the variable lies between 'min' and 'max'.
    return ot.Beta(p['a'], p['b'], p.get('min', 0.0), p.get('max', 1.0))


# To support another distribution, add a function that builds it from its parameters.
DISTRIBUTION_BUILDERS = {
    'NORMAL': _normal,
    'UNIFORM': lambda p: ot.Uniform(p['min'], p['max']),
    'BETA': _beta,
    'GAMMA': lambda p: ot.Gamma(p['alpha'], p['beta']),
}
ACCEPTED_DISTRIBUTIONS = list(DISTRIBUTION_BUILDERS)


class ExperimentalDesigner:
    """
    Builds the joint input distribution and samples it.

    `variables` maps each name to `{'distribution': name, 'parameters': {...}}`, with these parameters:

    * normal: `mu`, and either `sd` (standard deviation) or `var` (variance)
    * uniform: `min`, `max`
    * beta: shapes `a`, `b`, and optionally the bounds `min` (default 0) and `max` (default 1)
    * gamma: shape `alpha`, rate `beta`
    """

    def __init__(self, variables: dict):
        self.variables = {k: self._recognize_distributions(v) for k, v in variables.items()}
        distribution_class = getattr(ot, 'ComposedDistribution', None) or ot.JointDistribution
        self.distribution = distribution_class([v for v in self.variables.values()])
        self.distribution.setDescription([k for k in self.variables.keys()])
        self.input_dimension = self.distribution.getDimension()

    def get_lhs_design_numpy(self, sample_size: int):
        design = self._get_lhs_design(sample_size)
        return np.asarray(design)

    def get_lhs_design_pandas(self, sample_size: int):
        design = self._get_lhs_design(sample_size)
        return pd.DataFrame(np.asarray(design), columns=self.variables.keys())

    def _get_lhs_design(self, sample_size: int):
        experiment = ot.LHSExperiment(self.distribution, sample_size)
        samples = experiment.generate()
        return samples

    @staticmethod
    def _recognize_distributions(var: dict):
        build = DISTRIBUTION_BUILDERS.get(var[DISTR_KEY].upper())
        if build is None:
            raise ValueError(f"The only accepted distributions are: {', '.join(ACCEPTED_DISTRIBUTIONS)}.")
        return build(var[PARAM_KEY])


class PCArchitect:
    """
    Fits Polynomial Chaos Expansions.

    `variables` is described in `ExperimentalDesigner`. `q` (0 < q <= 1) controls how many interaction terms
    are kept: 1 keeps every term up to the maximum total degree, and smaller values drop interactions first.
    At the default degree of 3, q = 0.75 keeps all pairwise products and q = 0.5 keeps no interactions.
    """

    def __init__(self, variables: dict, q: float = 0.75):
        self.pc_expansion = None
        self.experimental_designer = ExperimentalDesigner(variables)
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
        """
        if not pc_expansion and not self.pc_expansion:
            raise ValueError("There is no Polynomial Chaos expansions to compute the Sobol indices.")
        elif pc_expansion:
            sobol_indices = [ot.FunctionalChaosSobolIndices(pc) for pc in pc_expansion]
        else:
            sobol_indices = [ot.FunctionalChaosSobolIndices(pc) for pc in self.pc_expansion]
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
            unique_indices = output_samples.index.unique()
            pc_list = [ot.metamodel.FunctionalChaosResult()] * len(unique_indices)
            for i, t in enumerate(unique_indices):
                part_df = np.asarray(output_samples.loc[[t]])
                pc_expansion = self._compute_pc_expansion(input_samples=np.asarray(input_samples),
                                                          output_samples=np.asarray(part_df),
                                                          output_description=tuple(output_samples.columns),
                                                          max_total_degree=max_total_degree)
                pc_list[i] = pc_expansion

            self.pc_expansion = tuple(pc_list)
            return tuple(pc_list)
        else:
            # One value per simulation, e.g. from .meas statements.
            pc_expansion = self._compute_pc_expansion(input_samples=np.asarray(input_samples),
                                                      output_samples=np.asarray(output_samples),
                                                      output_description=tuple(output_columns),
                                                      max_total_degree=max_total_degree)
            self.pc_expansion = (pc_expansion,)
            return self.pc_expansion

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
