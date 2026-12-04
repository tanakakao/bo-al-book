"""One-dimensional Toeplitz/SKI, Kronecker, preconditioning and SLQ."""

import numpy as np
from scipy.linalg import cholesky, cho_solve, matmul_toeplitz
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


def toeplitz_product(column, vector):
    return matmul_toeplitz((column, column), vector, check_finite=False, workers=1)


def kron_product(first, second, vector):
    grid = vector.reshape(first.shape[1], second.shape[1])
    return (first @ grid @ second.T).ravel()


def kron_solve(first, second, diagonal, vector):
    eigen_a, vectors_a = np.linalg.eigh(first)
    eigen_b, vectors_b = np.linalg.eigh(second)
    spectrum = eigen_a[:, None] * eigen_b[None, :] + diagonal
    if spectrum.min() <= 0:
        raise ValueError("positive joint spectrum required")
    grid = vector.reshape(len(first), len(second))
    coefficients = vectors_a.T @ grid @ vectors_b
    solution = vectors_a @ (coefficients / spectrum) @ vectors_b.T
    return solution.ravel(), float(np.log(spectrum).sum())


def interpolation_matrix(values, grid):
    values, grid = np.asarray(values), np.asarray(grid)
    if grid.ndim != 1 or len(grid) < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("grid must be a strictly increasing vector of length at least two")
    if values.ndim != 1 or np.any((values < grid[0]) | (values > grid[-1])):
        raise ValueError("1D evaluation points must be within the grid")
    left = np.clip(np.searchsorted(grid, values, side="right") - 1, 0, len(grid) - 2)
    weight = (values - grid[left]) / (grid[left + 1] - grid[left])
    data = np.column_stack((1. - weight, weight)).ravel()
    indices = np.column_stack((left, left + 1)).ravel()
    return csr_matrix((data, indices, np.arange(0, 2 * len(values) + 1, 2)),
                      shape=(len(values), len(grid)))


def ski_product(weights, column, vector, diagonal=0.):
    return weights @ toeplitz_product(column, weights.T @ vector) + diagonal * vector


def low_rank_preconditioner(root, diagonal):
    cap = np.eye(root.shape[1]) + root.T @ root / diagonal
    factor = cholesky(cap, lower=True)

    def apply(vector):
        small = cho_solve((factor, True), root.T @ vector)
        return vector / diagonal - root @ small / diagonal**2

    return LinearOperator((len(root), len(root)), matvec=apply, dtype=np.float64)


def solve_cg(product, rhs, preconditioner=None, tolerance=1e-9):
    operator = LinearOperator((len(rhs), len(rhs)), matvec=product, dtype=np.float64)
    iterations = 0

    def callback(_):
        nonlocal iterations
        iterations += 1

    solution, info = cg(operator, rhs, rtol=tolerance, atol=0., M=preconditioner,
                        maxiter=5 * len(rhs), callback=callback)
    rhs_norm = np.linalg.norm(rhs)
    residual = np.linalg.norm(product(solution) - rhs) / rhs_norm if rhs_norm else 0.
    return solution, {"iterations": iterations, "status": int(info), "relative_residual": float(residual)}


def lanczos_log_quadratic(product, probe, steps):
    """Approximate probe.T @ log(A) @ probe with a reorthogonalized basis."""
    norm = np.linalg.norm(probe)
    if norm == 0 or steps < 1:
        raise ValueError("need a nonzero probe and a positive step count")
    q = np.asarray(probe, dtype=float) / norm
    basis = []
    diagonal, off_diagonal = [], []
    for i in range(min(len(q), steps)):
        basis.append(q)
        z = product(q)
        if i:
            z -= off_diagonal[-1] * basis[-2]
        alpha = q @ z
        diagonal.append(alpha)
        z -= alpha * q
        # Retain the basis in this teaching implementation to limit lost orthogonality.
        for direction in basis:
            z -= (z @ direction) * direction
        beta = np.linalg.norm(z)
        if beta <= 1e-14 * max(1., abs(alpha)) or i + 1 == min(len(q), steps):
            break
        off_diagonal.append(beta)
        q = z / beta
    matrix = np.diag(diagonal) + np.diag(off_diagonal, k=1) + np.diag(off_diagonal, k=-1)
    nodes, vectors = np.linalg.eigh(matrix)
    if np.any(nodes <= 0):
        raise ValueError("nonpositive quadrature node, check matrix and precision")
    return float(norm**2 * (vectors[0]**2 @ np.log(nodes)))
