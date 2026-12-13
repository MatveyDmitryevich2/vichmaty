from collections.abc import Callable
from dataclasses import dataclass
from math import atan, cos, log, log10, sin, sqrt

import numpy as np


def max_norm(value):
    return float(np.max(np.abs(value)))


@dataclass
class ScalarProblem:
    title: str
    equation: Callable
    derivative: Callable
    iteration_map: Callable
    intervals: tuple
    interval: tuple
    start: float
    tolerance: float
    q: float
    min_derivative: float

    def error_bound(self, x):
        # По теореме Лагранжа ошибка не превосходит |F(x)| / min|F'(x)|.
        return abs(self.equation(x)) / self.min_derivative


@dataclass
class SystemProblem:
    title: str
    equation: Callable
    jacobian: Callable
    iteration_map: Callable
    box: tuple
    start: np.ndarray
    tolerance: float
    q: float

    def error_bound(self, u):
        # Невязка отображения простой итерации даёт оценку ошибки и для Ньютона.
        return max_norm(u - self.iteration_map(u)) / (1.0 - self.q)


def equation_3_d(x):
    return atan(x - 1.0) + 2.0 * x


def derivative_3_d(x):
    return 1.0 / (1.0 + (x - 1.0)**2) + 2.0


def iteration_3_d(x):
    return -0.5 * atan(x - 1.0)


def equation_3_z(x):
    return 2.0 * log10(x) - x / 2.0 + 1.0


def derivative_3_z(x):
    return 2.0 / (x * log(10.0)) - 0.5


def iteration_3_z(x):
    return 4.0 * log10(x) + 2.0


def equation_4_a(u):
    x, y = u
    return np.array([sin(x + 1.0) - y - 1.2, 2.0 * x + cos(y) - 2.0])


def jacobian_4_a(u):
    x, y = u
    return np.array([[cos(x + 1.0), -1.0], [2.0, -sin(y)]])


def iteration_4_a(u):
    x, y = u
    return np.array([1.0 - 0.5 * cos(y), sin(x + 1.0) - 1.2])


def equation_6_b(u):
    x, y = u
    return np.array([(x - 1.4)**2 - (y - 0.6)**2 - 1.0,
                     4.2 * x**2 + 8.8 * y**2 - 1.42])


def jacobian_6_b(u):
    x, y = u
    return np.array([[2.0 * (x - 1.4), -2.0 * (y - 0.6)],
                     [8.4 * x, 17.6 * y]])


def iteration_6_b_negative(u):
    x, y = u
    return np.array([1.4 - sqrt(1.0 + (y - 0.6)**2),
                     -sqrt((1.42 - 4.2 * x**2) / 8.8)])


def iteration_6_b_positive(u):
    x, y = u
    return np.array([1.4 - sqrt(1.0 + (y - 0.6)**2),
                     sqrt((1.42 - 4.2 * x**2) / 8.8)])


SCALAR_PROBLEMS = (
    ScalarProblem(
        title="IV.12.3.д",
        equation=equation_3_d, derivative=derivative_3_d, iteration_map=iteration_3_d,
        intervals=((0.0, 0.5),), interval=(0.0, 0.5), start=0.5,
        tolerance=1e-10, q=0.4, min_derivative=2.5,
    ),
    ScalarProblem(
        title="IV.12.3.з",
        equation=equation_3_z, derivative=derivative_3_z, iteration_map=iteration_3_z,
        intervals=((0.25, 0.5), (4.0, 5.0)), interval=(4.0, 5.0), start=5.0,
        tolerance=1e-10, q=1.0 / log(10.0),
        min_derivative=0.5 - 2.0 / (4.0 * log(10.0)),
    ),
)


SYSTEM_PROBLEMS = (
    SystemProblem(
        title="IV.12.4.а",
        equation=equation_4_a, jacobian=jacobian_4_a, iteration_map=iteration_4_a,
        box=((0.5, 0.6), (-0.21, -0.19)),
        start=np.array([0.6, -0.19]), tolerance=1e-3, q=0.11,
    ),
    SystemProblem(
        title="IV.12.6.б, y<0",
        equation=equation_6_b, jacobian=jacobian_6_b, iteration_map=iteration_6_b_negative,
        box=((-0.03, 0.01), (-0.404, -0.39)),
        start=np.array([0.01, -0.39]), tolerance=1e-5, q=0.71,
    ),
    SystemProblem(
        title="IV.12.6.б, y>0",
        equation=equation_6_b, jacobian=jacobian_6_b, iteration_map=iteration_6_b_positive,
        box=((0.34, 0.38), (0.30, 0.33)),
        start=np.array([0.34, 0.33]), tolerance=1e-5, q=0.60,
    ),
)
