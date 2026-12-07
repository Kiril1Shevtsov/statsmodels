"""

Created on Fri Mar 30 18:27:25 2012
Author: Josef Perktold
"""

import numpy as np

from statsmodels.sandbox.stats.multicomp import (
    MultiComparison,
    TukeyHSDResults,
    tukeyhsd,
)
from statsmodels.tools.validation import array_like, float_like, string_like

__all__ = ["MultiComparison", "pairwise_tukeyhsd", "pairwise_tukeyhsd_from_stats", "tukeyhsd"]


def pairwise_tukeyhsd(endog, groups, alpha=0.05, use_var="equal"):
    """
    Calculate all pairwise comparisons with TukeyHSD or Games-Howell

    Parameters
    ----------
    endog : array_like, 1d
        response variable
    groups : array_like, 1d
        array with groups, can be string or integers
    alpha : float, optional
        significance level for the test
    use_var : {"unequal", "equal"}, optional
        If ``use_var`` is "equal", then the Tukey-hsd pvalues are returned.
        Tukey-hsd assumes that (within) variances are the same across groups.
        If ``use_var`` is "unequal", then the Games-Howell pvalues are
        returned. This uses Welch's t-test for unequal variances with
        Satterthwaite's corrected degrees of freedom for each pairwise
        comparison.

    Returns
    -------
    results : TukeyHSDResults instance
        A results class containing relevant data and some post-hoc
        calculations, including adjusted p-value.

    See Also
    --------
    pairwise_tukeyhsd_from_stats
        Run the same comparisons from group summaries.
    MultiComparison
        Class for pairwise comparisons of multiple groups.
    tukeyhsd
        Compute simultaneous Tukey HSD comparisons from summary data.
    statsmodels.sandbox.stats.multicomp.TukeyHSDResults
        Results from a Tukey HSD comparison.

    Notes
    -----
    The results include the following attributes and methods:

    * ``reject`` is a boolean array indicating whether each comparison is
      statistically significant.
    * ``pvalues`` contains the adjusted p-values for each comparison.
    * ``summary()`` returns a printable table that includes the reject column.
    * ``summary_frame()`` returns a DataFrame with the comparison results.

    This is just a wrapper around tukeyhsd method of MultiComparison.
    Tukey-hsd is not robust to heteroscedasticity, i.e., variance differ across
    groups, especially if group sizes also vary. In those cases, the actual
    size (rejection rate under the Null hypothesis) might be far from the
    nominal size of the test.
    The Games-Howell method uses pairwise t-tests that are robust to differences
    in variances and approximately maintains size unless samples are very
    small.

    .. versionadded:: 0.15

        The `use_var` keyword and option for Games-Howell test.

    Examples
    --------
    The reject decisions and adjusted p-values can be accessed directly from
    the results instance.

    >>> import numpy as np
    >>> endog = np.array([1, 2, 3, 4, 5, 6])
    >>> groups = np.array(["a", "a", "b", "b", "c", "c"])
    >>> res = pairwise_tukeyhsd(endog, groups)
    >>> res.reject
    array([False,  True, False])
    >>> res.pvalues.round(3)
    array([0.129, 0.022, 0.129])

    """

    return MultiComparison(endog, groups).tukeyhsd(alpha=alpha, use_var=use_var)


def pairwise_tukeyhsd_from_stats(
    means, stds, nobs, *, groups=None, alpha=0.05, use_var="equal"
):
    """
    Compare all pairs of independent group means using summary statistics.

    Parameters
    ----------
    means : array_like
        Sample mean of each group, in the desired comparison order.
    stds : array_like
        Within-group sample standard deviations, using a divisor of ``nobs - 1``.
        These are not standard errors of the means.
    nobs : array_like
        Sample size of each group. Each size must be an integer of at least two.
    groups : array_like, optional
        Distinct group labels, in the same order as `means`. If omitted,
        groups are labeled with consecutive integers starting at zero.
    alpha : float, optional
        Family-wise significance level, between zero and one.
    use_var : {"equal", "unequal"}, optional
        Use Tukey's HSD (Tukey-Kramer for unequal sample sizes) with a pooled
        within-group variance, or Games-Howell with separate variances and
        Welch-Satterthwaite degrees of freedom for each pair.

    Returns
    -------
    TukeyHSDResults
        The same pairwise results as `pairwise_tukeyhsd`. Observation-level
        attributes `data` and `groups` are None because no raw data are used.

    See Also
    --------
    pairwise_tukeyhsd : Perform the comparisons on individual observations.

    Notes
    -----
    .. versionadded:: 0.16.0

    Examples
    --------
    >>> from statsmodels.stats.multicomp import pairwise_tukeyhsd_from_stats
    >>> res = pairwise_tukeyhsd_from_stats([3, 5, 8], [1, 2, 3], [8, 9, 7])
    >>> res.meandiffs
    array([2., 5., 3.])
    """
    means = array_like(means, "means", ndim=1)
    stds = array_like(stds, "stds", ndim=1)
    nobs = array_like(nobs, "nobs", ndim=1)
    if not len(means) == len(stds) == len(nobs) or len(means) < 2:
        raise ValueError("means, stds and nobs must have equal length of at least two")
    if not np.all(np.isfinite(means)):
        raise ValueError("means must be finite")
    if not np.all(np.isfinite(stds) & (stds >= 0)):
        raise ValueError("stds must be finite and nonnegative")
    if not np.all(np.isfinite(nobs) & (nobs >= 2) & (nobs == np.floor(nobs))):
        raise ValueError("sample sizes must be finite integers of at least two")
    if groups is None:
        groups = np.arange(len(means))
    else:
        groups = array_like(groups, "groups", ndim=1, dtype=None)
        if len(groups) != len(means):
            raise ValueError("groups must have the same length as means")
        if len(np.unique(groups)) != len(groups):
            raise ValueError("groups must have distinct labels")

    alpha = float_like(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in the range (0, 1)")
    use_var = string_like(use_var, "use_var", options=("equal", "unequal"), lower=False)
    variances = stds**2
    if use_var == "equal":
        variances = np.average(variances, weights=nobs - 1)
    return TukeyHSDResults._from_group_stats(means, nobs, variances, groups, alpha)
