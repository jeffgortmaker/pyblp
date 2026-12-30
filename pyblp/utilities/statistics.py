"""Standard statistical routines."""

import itertools
from typing import List, Optional, Tuple

import numpy as np
import scipy.linalg

from .algebra import approximately_invert, duplication_matrix, elimination_matrix
from .basics import Array, Error, Groups, interact_ids
from .. import exceptions


class IV(object):
    """Simple model for generalized instrumental variables estimation."""

    covariances: Array
    errors: List[Error]

    def __init__(self, X_list: List[Array], Z_list: List[Array], W: Array) -> None:
        """Pre-compute covariances."""

        # stack matrices
        X = np.vstack(X_list)
        Z = scipy.linalg.block_diag(*Z_list)

        # attempt to pre-compute covariances
        product = Z.T @ X
        covariances_inverse = product.T @ W @ product
        self.covariances, replacement = approximately_invert(covariances_inverse)

        # store any errors
        self.errors: List[Error] = []
        if replacement:
            self.errors.append(exceptions.LinearParameterCovariancesInversionError(covariances_inverse, replacement))

    def estimate(
        self,
        X_list: List[Array],
        Z_list: List[Array],
        W: Array,
        y_list: List[Array],
        jacobian_list: List[Array],
        convert_jacobians: bool,
    ) -> Tuple[Array, List[Array], List[Array]]:
        """Estimate parameters and compute residuals. Optionally convert Jacobians of y into Jacobians of residuals."""

        # stack matrices
        X = np.vstack(X_list)
        Z = scipy.linalg.block_diag(*Z_list)
        y = np.vstack(y_list)

        # estimate the model
        XZ = X.T @ Z
        parameters = self.covariances @ XZ @ W @ (Z.T @ y)
        residuals = y - X @ parameters

        # split the parameters and residuals into lists
        residuals_list = np.split(residuals, len(y_list), axis=0)

        # optionally convert Jacobians (making sure to never create a full square matrix)
        if convert_jacobians:
            jacobian = np.vstack(jacobian_list)
            with np.errstate(under='ignore'):
                jacobian -= X @ (self.covariances @ (XZ @ (W @ (Z.T @ jacobian))))
            jacobian_list = np.split(jacobian, len(jacobian_list), axis=0)

        return parameters, residuals_list, jacobian_list


def compute_gmm_weights(S: Array, summed_S: Optional[Array] = None) -> Tuple[Array, List[Error]]:
    """Compute a GMM weighting matrix. Since multi-way clustered moment covariances need not be PSD, if clustered ones
    are not, their negative eigenvalues are replaced with zeros and the weighting matrix is a pseudo-inverse of this
    reduced-rank matrix. Clustered covariances are accompanied by the sum of their terms.
    """
    errors: List[Error] = []

    # use a pseudo-inverse of clustered covariances with negative eigenvalues replaced with zeros
    if summed_S is not None:
        _, W, replaced = replace_negative_eigenvalues(S, summed_S)
        if replaced > 0:
            errors.append(exceptions.ReducedRankWeightingMatrixError(replaced, S.shape[0]))
            return W, errors

    # invert the matrix and handle any errors
    W, replacement = approximately_invert(S)
    if replacement:
        errors.append(exceptions.GMMMomentCovariancesInversionError(S, replacement))
    if np.isnan(W).any():
        errors.append(exceptions.InvalidMomentCovariancesError())

    # enforce shape and symmetry
    return np.c_[W + W.T] / 2, errors


def compute_gmm_moment_covariances(
    u_list: List[Array],
    Z_list: List[Array],
    covariance_type: str,
    clustering_ids: Array,
    center_moments: bool,
) -> Tuple[Array, Array]:
    """Compute covariances between moments. Also compute the sum of the terms that are combined for multi-way
    clustering, which is otherwise the same matrix.
    """

    # count dimensions
    N = u_list[0].shape[0]

    # compute the moment covariances
    if covariance_type == 'unadjusted':
        pairs = list(zip(u_list, Z_list))
        S = np.block([[compute_gmm_error_covariance(u1, u2) * (Z1.T @ Z2) for u2, Z2 in pairs] for u1, Z1 in pairs]) / N
        summed_S = S
    else:
        g = compute_gmm_moments(u_list, Z_list)
        if center_moments:
            g -= g.mean(axis=0)
        if covariance_type == 'clustered':
            S, summed_S = compute_clustered_moment_covariances(g, clustering_ids)
        else:
            S = summed_S = g.T @ g / N

    # enforce shape and symmetry
    return np.c_[S + S.T] / 2, np.c_[summed_S + summed_S.T] / 2


def compute_clustered_moment_covariances(g: Array, clustering_ids: Array) -> Tuple[Array, Array]:
    """Compute clustered covariances between moments, which are multi-way clustered if there are multiple columns of
    clustering IDs. Also compute the sum of the one-way clustered covariances that they combine.
    """

    # count dimensions
    N = g.shape[0]
    L = clustering_ids.shape[1]

    # combine covariances clustered by the intersection of each nonempty subset of clustering dimensions with the
    #   inclusion-exclusion formula of Cameron, Gelbach, and Miller (2011), adding subsets with an odd number of
    #   dimensions and subtracting the others (with one dimension, these are just the one-way clustered covariances)
    S = np.zeros((g.shape[1], g.shape[1]), g.dtype)
    summed_S = np.zeros_like(S)
    for size in range(1, L + 1):
        for subset in itertools.combinations(range(L), size):
            g_subset = Groups(interact_ids(*(clustering_ids[:, dimension] for dimension in subset))).sum(g)
            S_subset = g_subset.T @ g_subset
            S += (-1)**(size + 1) * S_subset
            summed_S += S_subset
    return S / N, summed_S / N


def replace_negative_eigenvalues(x: Array, summed_x: Array) -> Tuple[Array, Array, int]:
    """Replace any negative eigenvalues of a symmetric matrix with zeros, which is what Cameron, Gelbach, and Miller
    (2011) suggest for multi-way clustered covariance matrices that are not PSD. Also compute a pseudo-inverse of the
    resulting matrix, and count the replaced eigenvalues. If there are none, the matrix is returned unchanged.

    So that results do not depend on units of measurement, the matrix is first divided by standard deviations. These are
    from the sum of the PSD terms that are added and subtracted to form the matrix because its own diagonal elements can
    be negative or arbitrarily close to zero.
    """
    if x.size == 0 or not np.isfinite(x).all() or not np.isfinite(summed_x).all():
        return x, np.full_like(x, np.nan), 0

    # compute eigenvalues in units of standard deviations
    variances = summed_x.diagonal()
    scales = np.sqrt(np.where(variances > 0, variances, 1))
    units = np.outer(scales, scales)
    eigenvalues, eigenvectors = scipy.linalg.eigh(x / units)

    # to ignore numerical error, treat eigenvalues as zero if they are smaller in magnitude than a tolerance relative to
    #   the largest one, which may itself be negative
    tolerance = x.shape[0] * np.finfo(eigenvalues.dtype).eps * np.abs(eigenvalues).max()
    replaced = int((eigenvalues < -tolerance).sum())
    positive = eigenvalues > tolerance
    eigenvalues, eigenvectors = eigenvalues[positive], eigenvectors[:, positive]
    inverse = ((eigenvectors / eigenvalues) @ eigenvectors.T) / units
    if replaced > 0:
        x = units * ((eigenvectors * eigenvalues) @ eigenvectors.T)
    return np.c_[x + x.T] / 2, np.c_[inverse + inverse.T] / 2, replaced


def compute_gmm_parameter_sensitivity(W: Array, mean_G: Array, P: int, ML: int) -> Tuple[Array, List[Error]]:
    """Compute the sensitivity of GMM parameter estimates to moments. The first P columns of the Jacobian are for
    optimized parameters, and the others are for linear parameters that are concentrated out with GMM on the first ML
    moments.
    """
    errors: List[Error] = []
    M = mean_G.shape[0]
    theta_G = mean_G[:, :P]
    linear_G = mean_G[:, P:]

    # attempt to compute how concentrated out parameters respond to optimized parameters and moments
    linear_W = W[:ML, :ML]
    linear_covariances_inverse = linear_G[:ML].T @ linear_W @ linear_G[:ML]
    linear_covariances, linear_replacement = approximately_invert(linear_covariances_inverse)
    if linear_replacement:
        errors.append(exceptions.LinearParameterCovariancesInversionError(
            linear_covariances_inverse, linear_replacement
        ))
    concentration = linear_covariances @ linear_G[:ML].T @ linear_W
    theta_response = -concentration @ theta_G[:ML]
    moments_response = -np.c_[concentration, np.zeros((concentration.shape[0], M - ML), concentration.dtype)]

    # attempt to compute the sensitivity of optimized parameters from the Jacobian along the concentrated path
    path_G = theta_G + linear_G @ theta_response
    covariances_inverse = path_G.T @ W @ path_G
    covariances, replacement = approximately_invert(covariances_inverse)
    if replacement:
        errors.append(exceptions.GMMParameterCovariancesInversionError(covariances_inverse, replacement))
    theta_sensitivity = -covariances @ path_G.T @ W @ (np.eye(M) + linear_G @ moments_response)

    # stack the sensitivities
    sensitivity = np.r_[theta_sensitivity, moments_response + theta_response @ theta_sensitivity]
    return sensitivity, errors


def compute_gmm_parameter_covariances(
    sensitivity: Array, S: Array, summed_S: Optional[Array] = None
) -> Tuple[Array, List[Error]]:
    """Estimate GMM parameter covariances. Clustered moment covariances are accompanied by the sum of their terms."""
    errors: List[Error] = []
    with np.errstate(invalid='ignore'):
        covariances = sensitivity @ S @ sensitivity.T

    # enforce shape and symmetry
    covariances = np.c_[covariances + covariances.T] / 2

    # since multi-way clustered moment covariances need not be PSD, neither do clustered parameter covariances, so if
    #   they are not, replace their negative eigenvalues with zeros, as suggested by Cameron, Gelbach, and Miller (2011)
    if summed_S is not None:
        with np.errstate(invalid='ignore'):
            summed_covariances = sensitivity @ summed_S @ sensitivity.T
        covariances, _, replaced = replace_negative_eigenvalues(covariances, summed_covariances)
        if replaced > 0:
            errors.append(exceptions.IndefiniteParameterCovariancesError(replaced, covariances.shape[0]))

    return covariances, errors


def compute_gmm_error_covariance(u1: Array, u2: Array) -> Array:
    """Compute the covariance between two error terms."""
    return np.cov(u1.flatten(), u2.flatten(), bias=True)[0][1]


def compute_gmm_moments(u_list: List[Array], Z_list: List[Array]) -> Array:
    """Compute GMM moments."""
    return np.hstack([u * Z for u, Z in zip(u_list, Z_list)])


def compute_gmm_moments_mean(u_list: List[Array], Z_list: List[Array]) -> Array:
    """Compute GMM moments, averaged across observations."""
    return np.c_[compute_gmm_moments(u_list, Z_list).mean(axis=0)]


def compute_gmm_moments_jacobian_mean(jacobian_list: List[Array], Z_list: List[Array]) -> Array:
    """Compute the Jacobian of GMM moments with respect to parameters, averaged across observations."""
    return np.concatenate([j[:, None] * Z[:, :, None] for j, Z in zip(jacobian_list, Z_list)], axis=1).mean(axis=0)


def compute_sigma_squared_vector_covariances(sigma: Array, sigma_vector_covariances: Array) -> Array:
    """Use the delta method to transform the asymptotic covariance matrix of vech(sigma) into the asymptotic covariance
    matrix of vech(sigma * sigma') where sigma is a lower triangular Cholesky root of parameters. See Section 10.5.4 in
    the Handbook of Matrices (Lutkepohl and Lutkepohl).
    """
    if sigma_vector_covariances.size == 0:
        return sigma_vector_covariances

    k = sigma.shape[0]
    L = elimination_matrix(k)
    D = duplication_matrix(k)
    I = np.eye(k)
    jacobian = 2 * scipy.linalg.pinv(D) @ np.kron(sigma, I) @ L.T
    return jacobian @ sigma_vector_covariances @ jacobian.T
