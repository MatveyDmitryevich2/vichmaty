from bisect import bisect_left


def newton_backward(x, y, point):
    """Многочлен Ньютона назад для равноотстоящих узлов."""
    h = x[1] - x[0]
    differences = list(y)
    value = differences[-1]
    factor = 1.0
    for order in range(1, len(x)):
        differences = [right - left for left, right in zip(differences, differences[1:])]
        factor *= (point - x[-order]) / (order * h)
        value += differences[-1] * factor
    return value


def spline_moments(x, y):
    """Правая прогонка для моментов c_i = S''(x_i) при c_0 = c_n = 0."""
    n = len(x) - 1
    alpha = [0.0] * n
    beta = [0.0] * n

    # Прямой ход по формуле c_i = alpha_i * c_(i+1) + beta_i.
    for i in range(1, n):
        h_left = x[i] - x[i - 1]
        h_right = x[i + 1] - x[i]
        slope_left = (y[i] - y[i - 1]) / h_left
        slope_right = (y[i + 1] - y[i]) / h_right
        rhs = 6 * (slope_right - slope_left)
        denominator = 2 * (h_left + h_right) + h_left * alpha[i - 1]
        alpha[i] = -h_right / denominator
        beta[i] = (rhs - h_left * beta[i - 1]) / denominator

    # Обратный ход от известного c_n = 0.
    moments = [0.0] * (n + 1)
    for i in range(n - 1, 0, -1):
        moments[i] = alpha[i] * moments[i + 1] + beta[i]
    return moments


def cubic_spline(x, y, point):
    moments = spline_moments(x, y)
    # Справа от таблицы продолжаем многочлен последнего отрезка.
    i = min(max(bisect_left(x, point), 1), len(x) - 1)
    h = x[i] - x[i - 1]
    a = y[i]
    c = moments[i]
    d = (c - moments[i - 1]) / h
    b = (y[i] - y[i - 1]) / h + h * c / 2 - h**2 * d / 6
    dx = point - x[i]
    return a + b * dx + c * dx**2 / 2 + d * dx**3 / 6


def least_squares_line(x, y, point):
    """Прямая P_1(x) = a_0 + a_1*x, минимизирующая сумму квадратов отклонений."""
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    numerator = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
    denominator = sum((xi - x_mean)**2 for xi in x)
    a1 = numerator / denominator
    a0 = y_mean - a1 * x_mean
    return a0 + a1 * point
