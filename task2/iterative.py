import numpy as np


OMEGA = 1.1


def norm(vector):
    return float(np.linalg.norm(vector))


class Iteration:
    def __init__(self, matrix, rhs, tolerance):
        self.matrix = matrix
        self.rhs = rhs
        self.tolerance = tolerance
        self.x = np.zeros_like(rhs, dtype=float)
        self.residuals = []
        self.status = None
        self.record()

    def record(self):
        value = norm(self.rhs - self.matrix @ self.x)
        self.residuals.append(value)
        if not np.isfinite(value):
            self.status = "Переполнение или NaN"
        elif value <= self.tolerance:
            self.status = "Сошёлся"
        return self.status is not None

    def finish(self, status):
        self.status = status
        return self


def jacobi(matrix, rhs, tolerance, max_iterations):
    state = Iteration(matrix, rhs, tolerance)
    if state.status is not None:
        return state
    diagonal = np.diag(matrix)
    if np.any(diagonal == 0.0):
        return state.finish("Нулевой диагональный элемент")
    remainder = matrix - np.diag(diagonal)

    for _ in range(max_iterations):
        state.x = (rhs - remainder @ state.x) / diagonal
        if state.record():
            return state
    return state.finish("Лимит итераций")


def gauss_seidel(matrix, rhs, tolerance, max_iterations):
    return relaxation(matrix, rhs, tolerance, max_iterations, omega=1.0)


def sor(matrix, rhs, tolerance, max_iterations, omega=OMEGA):
    if not 1 < omega < 2:
        state = Iteration(matrix, rhs, tolerance)
        return state.finish("Для верхней релаксации нужно 1 < omega < 2")
    return relaxation(matrix, rhs, tolerance, max_iterations, omega)


def relaxation(matrix, rhs, tolerance, max_iterations, omega):
    """При omega = 1 шаг релаксации совпадает с шагом Зейделя."""
    state = Iteration(matrix, rhs, tolerance)
    if state.status is not None:
        return state
    if np.any(np.diag(matrix) == 0.0):
        return state.finish("Нулевой диагональный элемент")

    for _ in range(max_iterations):
        previous = state.x.copy()
        for i in range(len(rhs)):
            left = matrix[i, :i] @ state.x[:i]
            right = matrix[i, i + 1:] @ previous[i + 1:]
            value = (rhs[i] - left - right) / matrix[i, i]
            state.x[i] = (1.0 - omega) * previous[i] + omega * value
        if state.record():
            return state
    return state.finish("Лимит итераций")


def gradient_descent(matrix, rhs, tolerance, max_iterations):
    state = Iteration(matrix, rhs, tolerance)
    if state.status is not None:
        return state

    for _ in range(max_iterations):
        residual = rhs - matrix @ state.x
        direction = matrix.T @ residual
        image = matrix @ direction
        denominator = float(image @ image)
        if denominator == 0.0:
            return state.finish("Срыв: нулевое направление спуска")
        alpha = float(direction @ direction) / denominator
        state.x += alpha * direction
        if state.record():
            return state
    return state.finish("Лимит итераций")


def minimal_residual(matrix, rhs, tolerance, max_iterations):
    state = Iteration(matrix, rhs, tolerance)
    if state.status is not None:
        return state

    for _ in range(max_iterations):
        residual = rhs - matrix @ state.x
        image = matrix @ residual
        denominator = float(image @ image)
        if denominator == 0.0:
            return state.finish("Срыв: A r = 0 при ненулевой невязке")
        alpha = float(image @ residual) / denominator
        if alpha == 0.0:
            return state.finish("Стагнация метода минимальных невязок")
        state.x += alpha * residual
        if state.record():
            return state
    return state.finish("Лимит итераций")


def conjugate_gradient_normal(matrix, rhs, tolerance, max_iterations):
    state = Iteration(matrix, rhs, tolerance)
    if state.status is not None:
        return state
    residual = rhs - matrix @ state.x
    gradient = matrix.T @ residual
    direction = gradient.copy()
    gradient_squared = float(gradient @ gradient)

    for _ in range(max_iterations):
        image = matrix @ direction
        denominator = float(image @ image)
        if denominator == 0.0 or gradient_squared == 0.0:
            return state.finish("Срыв CGNR: нулевое направление")
        alpha = gradient_squared / denominator
        state.x += alpha * direction
        residual -= alpha * image
        if state.record():
            return state
        gradient = matrix.T @ residual
        new_gradient_squared = float(gradient @ gradient)
        beta = new_gradient_squared / gradient_squared
        direction = gradient + beta * direction
        gradient_squared = new_gradient_squared
    return state.finish("Лимит итераций")


def bicgstab(matrix, rhs, tolerance, max_iterations):
    state = Iteration(matrix, rhs, tolerance)
    if state.status is not None:
        return state
    residual = rhs - matrix @ state.x
    shadow = residual.copy()
    direction = np.zeros_like(rhs, dtype=float)
    image = np.zeros_like(rhs, dtype=float)
    rho_previous = alpha = omega = 1.0
    epsilon = np.finfo(float).eps

    for k in range(max_iterations):
        rho = float(shadow @ residual)
        if abs(rho) <= epsilon * norm(shadow) * norm(residual):
            return state.finish("Срыв BiCGSTAB: нулевое скалярное произведение")
        if k == 0:
            direction = residual.copy()
        else:
            beta = (rho / rho_previous) * (alpha / omega)
            direction = residual + beta * (direction - omega * image)
        image = matrix @ direction
        denominator = float(shadow @ image)
        if abs(denominator) <= epsilon * norm(shadow) * norm(image):
            return state.finish("Срыв BiCGSTAB при вычислении alpha")
        alpha = rho / denominator
        intermediate = residual - alpha * image
        candidate = state.x + alpha * direction
        if norm(rhs - matrix @ candidate) <= tolerance:
            state.x = candidate
            state.record()
            return state
        image_intermediate = matrix @ intermediate
        denominator = float(image_intermediate @ image_intermediate)
        if denominator == 0.0:
            return state.finish("Срыв BiCGSTAB при вычислении omega")
        omega = float(image_intermediate @ intermediate) / denominator
        if omega == 0.0:
            return state.finish("Срыв BiCGSTAB: omega = 0")
        state.x = candidate + omega * intermediate
        residual = intermediate - omega * image_intermediate
        if state.record():
            return state
        rho_previous = rho
    return state.finish("Лимит итераций")
