"""
This file contains analytic implementations of rotation methods.
"""

import numpy as np
import scipy as sp


def target_rotation(A, H, full_rank=False):
    r"""
    Analytically performs orthogonal rotations towards a target matrix,
    i.e., we minimize:

    .. math::
        \phi(L) =\frac{1}{2}\|AT-H\|^2.

    where :math:`T` is an orthogonal matrix. This problem is also known as
    an orthogonal Procrustes problem.

    Under the assumption that :math:`A^*H` has full rank, the analytical
    solution :math:`T` is given by:

    .. math::
        T = (A^*HH^*A)^{-\frac{1}{2}}A^*H,

    see Green (1952). In other cases the solution is given by :math:`T = UV`,
    where :math:`U` and :math:`V` result from the singular value decomposition
    of :math:`A^*H`:

    .. math::
        A^*H = U\Sigma V,

    see Schonemann (1966).

    Parameters
    ----------
    A : ndarray
        Non-rotated factors.
    H : ndarray
        Target matrix.
    full_rank : bool, optional
        If set to True full rank is assumed. Default is False.

    Returns
    -------
    ndarray
        The rotation matrix :math:`T`.

    References
    ----------
    [1] Green (1952, Psychometrika) - The orthogonal approximation of an
    oblique structure in factor analysis

    [2] Schonemann (1966) - A generalized solution of the orthogonal
    procrustes problem

    [3] Gower, Dijksterhuis (2004) - Procrustes problems
    """
    ATH = A.T.dot(H)
    if full_rank or np.linalg.matrix_rank(ATH) == A.shape[1]:
        T = sp.linalg.fractional_matrix_power(ATH.dot(ATH.T), -1/2).dot(ATH)
    else:
        U, D, V = np.linalg.svd(ATH, full_matrices=False)
        T = U.dot(V)
    return T


def procrustes(A, H):
    r"""
    Analytically solves the following Procrustes problem:

    .. math::
        \phi(L) =\frac{1}{2}\|AT-H\|^2.

    (With no further conditions on :math:`H`)

    Under the assumption that :math:`A^*H` has full rank, the analytical
    solution :math:`T` is given by:

    .. math::
        T = (A^*HH^*A)^{-\frac{1}{2}}A^*H,

    see Navarra, Simoncini (2010).

    Parameters
    ----------
    A : ndarray
        Non-rotated factors.
    H : ndarray
        Target matrix.

    Returns
    -------
    ndarray
        The rotation matrix :math:`T`.

    References
    ----------
    [1] Navarra, Simoncini (2010) - A guide to empirical orthogonal functions
    for climate data analysis
    """
    return np.linalg.inv(A.T.dot(A)).dot(A.T).dot(H)


def promax(A, k=2):
    r"""
    Perform Promax oblique rotation of a loading matrix.

    Parameters
    ----------
    A : ndarray
        Unrotated loading matrix, with variables in rows and factors in columns.
    k : float, optional
        Positive power applied to the absolute varimax loadings, preserving
        their signs. With a power of one the result is the varimax pattern.

    Returns
    -------
    L : ndarray
        Rotated pattern matrix.
    T : ndarray
        Oblique transformation in the convention of `rotate_factors`:
        ``L @ T.T`` is `A` and ``T.T @ T`` is the factor correlation matrix.

    Notes
    -----
    Starting with the varimax rotation :math:`V` (without Kaiser normalization),
    fit the signed-power target :math:`H_{ij} = \mathrm{sign}(V_{ij}) |V_{ij}|^k`
    by least squares. Rescale the solution so the factors have unit variance.

    .. versionchanged:: 0.16.0
       The target uses the specified power, including at zero loadings, and
       the returned loadings are the oblique pattern, not the factor structure.

    References
    ----------
    Hendrickson, A. E. and White, P. O. (1964). Promax: A quick method for
    rotation to oblique simple structure. British Journal of Statistical
    Psychology, 17, 65-70.
    """
    assert k > 0
    from ._wrappers import rotate_factors

    V, _ = rotate_factors(A, "varimax")
    target = np.sign(V) * np.abs(V) ** k
    coef = np.linalg.lstsq(A, target, rcond=None)[0]
    # The factor transformation is the inverse transpose of the pattern
    # transformation. Give each factor unit variance without changing L @ T.T.
    T = np.linalg.inv(coef).T
    scale = np.linalg.norm(T, axis=0)
    return A @ (coef * scale), T / scale
