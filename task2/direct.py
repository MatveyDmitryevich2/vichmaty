import numpy as np


def back_substitution(upper, rhs):
    solution = np.zeros_like(rhs, dtype=float)
    for i in range(len(rhs) - 1, -1, -1):
        solution[i] = (rhs[i] - upper[i, i + 1:] @ solution[i + 1:]) / upper[i, i]
    return solution


def gauss(matrix, rhs):
    upper = matrix.astype(float)
    transformed = rhs.astype(float)
    n = len(rhs)
    pivot_tolerance = np.finfo(float).eps * np.max(np.sum(np.abs(matrix), axis=1))

    for k in range(n):
        pivot = k + int(np.argmax(np.abs(upper[k:, k])))
        if abs(upper[pivot, k]) <= pivot_tolerance:
            raise ArithmeticError("Матрица вырождена или численно близка к вырожденной.")
        if pivot != k:
            upper[[k, pivot]] = upper[[pivot, k]]
            transformed[[k, pivot]] = transformed[[pivot, k]]
        for i in range(k + 1, n):
            multiplier = upper[i, k] / upper[k, k]
            upper[i, k + 1:] -= multiplier * upper[k, k + 1:]
            upper[i, k] = 0.0
            transformed[i] -= multiplier * transformed[k]

    return back_substitution(upper, transformed)


def lu_factorization(matrix):
    n = matrix.shape[0]
    lower = np.eye(n)
    upper = np.zeros_like(matrix, dtype=float)
    pivot_tolerance = np.finfo(float).eps * np.max(np.sum(np.abs(matrix), axis=1))

    for k in range(n):
        for j in range(k, n):
            upper[k, j] = matrix[k, j] - lower[k, :k] @ upper[:k, j]
        if abs(upper[k, k]) <= pivot_tolerance:
            raise ArithmeticError("LU-разложение без перестановок неприменимо.")
        for i in range(k + 1, n):
            lower[i, k] = (matrix[i, k] - lower[i, :k] @ upper[:k, k]) / upper[k, k]

    return lower, upper


def lu_solve(matrix, rhs):
    lower, upper = lu_factorization(matrix)
    intermediate = np.zeros_like(rhs, dtype=float)
    for i in range(len(rhs)):
        intermediate[i] = rhs[i] - lower[i, :i] @ intermediate[:i]
    return back_substitution(upper, intermediate)
