from math import exp
from pathlib import Path

from methods import gauss, midpoint_rectangles, monte_carlo, simpson, trapezoids


# VII.9.5б. Значения f(x) в узлах от 0 до 1 с шагом 0.125.
VALUES = [
    0.000000, 0.021470, 0.293050, 0.494105, 0.541341,
    0.516855, 0.468617, 0.416531, 0.367879,
]


def integrand(x):
    if x == 0:
        return 0.0
    return exp(-1 / x) / x**2


def main():
    a, b = 0.0, 1.0
    h = (b - a) / (len(VALUES) - 1)
    exact = exp(-1)

    # Нечётные узлы таблицы — середины четырёх отрезков ширины 2h.
    rectangles = midpoint_rectangles(VALUES[1::2], 2 * h)
    trapezoids_h = trapezoids(VALUES, h)
    trapezoids_2h = trapezoids(VALUES[::2], 2 * h)
    richardson = trapezoids_h + (trapezoids_h - trapezoids_2h) / 3
    simpson_value = simpson(VALUES, h)
    results = [
        ("Средние прямоугольники (2h)", rectangles),
        ("Трапеции (2h)", trapezoids_2h),
        ("Трапеции (h)", trapezoids_h),
        ("Трапеции с уточнением Ричардсона", richardson),
        ("Симпсон (h)", simpson_value),
    ]
    for n in (2, 3, 4):
        results.append((f"Гаусс (n = {n})", gauss(integrand, a, b, n)))

    samples = 100_000
    seed = 42
    estimate = monte_carlo(integrand, a, b, samples, seed)
    results.append((f"Монте-Карло (N = {samples})", estimate))

    report = [
        "VII.9.5б. Численное интегрирование на [0, 1].",
        "В таблице заданы значения f(x) = exp(-1/x) / x² с шагом h = 0.125.",
        "В точке x = 0 предельное значение функции равно нулю.",
        f"Первообразная exp(-1/x) даёт точное значение интеграла I = exp(-1) ≈ {exact:.10f}.",
        "",
        "В формулах Ньютона–Котеса использованы значения из таблицы.",
        "Для Гаусса и Монте-Карло значения в новых точках вычислены по формуле f(x).",
        f"В методе Монте-Карло точки равномерно распределены на [0, 1], seed = {seed}.",
        "",
        f"{'Метод':<34} {'Интеграл':>14} {'Абс. ошибка':>14}",
    ]
    for name, value in results:
        error = abs(value - exact)
        report.append(f"{name:<34} {value:>14.10f} {error:>14.6e}")
    report.extend([
        "",
        "Для трапеций I_R = I_h + (I_h − I_2h) / 3.",
        "Уточнение Ричардсона и формула Симпсона дали одинаковый результат",
        f"I_R = I_S ≈ {simpson_value:.10f}.",
    ])

    text = "\n".join(report) + "\n"
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    (directory / "report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
