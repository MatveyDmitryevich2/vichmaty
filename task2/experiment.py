from dataclasses import dataclass

import numpy as np

from direct import gauss, lu_solve
from iterative import (
    OMEGA,
    bicgstab,
    conjugate_gradient_normal,
    gauss_seidel,
    gradient_descent,
    jacobi,
    minimal_residual,
    norm,
    sor,
)


RTOL = 1e-12
ATOL = 1e-14
MAX_ITERATIONS = 10_000


@dataclass
class Result:
    key: str
    name: str
    solution: np.ndarray | None
    residual: float
    history: list[float]
    status: str


def read_system(path):
    data = np.loadtxt(path, dtype=float, ndmin=2, encoding="utf-8")
    if data.shape[1] != data.shape[0] + 1:
        raise ValueError("В system.txt нужны n строк и n+1 чисел в каждой: A | b.")
    return data[:, :-1], data[:, -1]


def solve_system(matrix, rhs):
    results = []
    tolerance = max(ATOL, RTOL * norm(rhs))
    for key, name, solver in (
        ("gauss", "Гаусс с выбором главного элемента", gauss),
        ("lu", "LU-разложение", lu_solve),
    ):
        try:
            solution = solver(matrix, rhs)
            residual = norm(rhs - matrix @ solution)
            status = "Решено" if np.isfinite(residual) else "Переполнение или NaN"
            results.append(Result(key, name, solution, residual, [], status))
        except ArithmeticError as error:
            results.append(Result(key, name, None, float("nan"), [], str(error)))

    methods = (
        ("jacobi", "Якоби", jacobi),
        ("gauss_seidel", "Зейдель", gauss_seidel),
        ("sor", f"Верхняя релаксация (omega={OMEGA:g})", sor),
        ("gradient_descent", "Градиентный спуск (НК)", gradient_descent),
        ("minimal_residual", "Минимальные невязки", minimal_residual),
        ("cgnr", "Сопряжённые градиенты (CGNR)", conjugate_gradient_normal),
        ("bicgstab", "BiCGSTAB", bicgstab),
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for key, name, solver in methods:
            state = solver(matrix, rhs, tolerance, MAX_ITERATIONS)
            results.append(
                Result(key, name, state.x, state.residuals[-1], state.residuals, state.status)
            )
    return results
