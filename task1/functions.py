from math import cos, exp, log, sin, sqrt


def sin_square(x):
    return sin(x**2)


def sin_square_derivative(x):
    return 2.0 * x * cos(x**2)


def cos_sin(x):
    return cos(sin(x))


def cos_sin_derivative(x):
    return -sin(sin(x)) * cos(x)


def exp_sin_cos(x):
    return exp(sin(cos(x)))


def exp_sin_cos_derivative(x):
    return -exp(sin(cos(x))) * cos(cos(x)) * sin(x)


def log_shift(x):
    return log(x + 3.0)


def log_shift_derivative(x):
    return 1.0 / (x + 3.0)


def sqrt_shift(x):
    return sqrt(x + 3.0)


def sqrt_shift_derivative(x):
    return 1.0 / (2.0 * sqrt(x + 3.0))


FUNCTIONS = (
    ("01_sin_square", r"\sin(x^2)", sin_square, sin_square_derivative),
    ("02_cos_sin", r"\cos(\sin x)", cos_sin, cos_sin_derivative),
    (
        "03_exp_sin_cos",
        r"\exp(\sin(\cos x))",
        exp_sin_cos,
        exp_sin_cos_derivative,
    ),
    ("04_log_shift", r"\ln(x+3)", log_shift, log_shift_derivative),
    ("05_sqrt_shift", r"(x+3)^{0.5}", sqrt_shift, sqrt_shift_derivative),
)
