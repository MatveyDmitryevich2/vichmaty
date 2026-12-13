import numpy as np

from problems import max_norm


MAX_ITERATIONS = 1000


def bisection(problem):
    a, b = problem.interval
    left_value = problem.equation(a)
    for k in range(1, MAX_ITERATIONS + 1):
        x = (a + b) / 2
        value = problem.equation(x)
        error = 0.0 if value == 0 else (b - a) / 2
        if error <= problem.tolerance:
            return x, k, error
        if left_value * value < 0:
            b = x
        else:
            a, left_value = x, value
    raise ArithmeticError("Метод половинного деления не достиг заданной точности.")


def fixed_point(problem):
    point = problem.start
    q = problem.q
    for k in range(1, MAX_ITERATIONS + 1):
        next_point = problem.iteration_map(point)
        error = q / (1 - q) * max_norm(next_point - point)
        if error <= problem.tolerance:
            return next_point, k, error
        point = next_point
    raise ArithmeticError("Метод простой итерации не достиг заданной точности.")


def scalar_newton(problem, modified=False):
    x = problem.start
    derivative = problem.derivative(x)
    for k in range(1, MAX_ITERATIONS + 1):
        x -= problem.equation(x) / derivative
        error = problem.error_bound(x)
        if error <= problem.tolerance:
            return x, k, error
        if not modified:
            derivative = problem.derivative(x)
    raise ArithmeticError("Метод Ньютона не достиг заданной точности.")


def system_newton(problem, modified=False):
    point = problem.start.copy()
    jacobian = problem.jacobian(point)
    for k in range(1, MAX_ITERATIONS + 1):
        correction = np.linalg.solve(jacobian, -problem.equation(point))
        point += correction
        error = problem.error_bound(point)
        if error <= problem.tolerance:
            return point, k, error
        if not modified:
            jacobian = problem.jacobian(point)
    raise ArithmeticError("Метод Ньютона для системы не достиг заданной точности.")
