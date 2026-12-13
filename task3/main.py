from pathlib import Path

import numpy as np

from methods import bisection, fixed_point, scalar_newton, system_newton
from problems import SCALAR_PROBLEMS, SYSTEM_PROBLEMS, ScalarProblem, max_norm


def solve_problem(problem):
    scalar = isinstance(problem, ScalarProblem)
    newton = scalar_newton if scalar else system_newton
    results = []
    if scalar:
        results.append(("Половинное деление", bisection(problem)))
    results.extend([
        ("Простая итерация", fixed_point(problem)),
        ("Ньютон", newton(problem)),
        ("Модифицированный Ньютон", newton(problem, modified=True)),
    ])
    return results


def main():
    report = []
    for problem in (*SCALAR_PROBLEMS, *SYSTEM_PROBLEMS):
        report.append(f"{problem.title}, ε = {problem.tolerance:g}.")
        if isinstance(problem, ScalarProblem):
            intervals = ", ".join(f"[{a:g}, {b:g}]" for a, b in problem.intervals)
            a, b = problem.interval
            report.append(f"Отрезки отделения корней {intervals}. Уточняем корень на [{a:g}, {b:g}].")
            coordinates = f"{'x':>14}"
        else:
            (a, b), (c, d) = problem.box
            report.append(f"Область решения [{a:g}, {b:g}] × [{c:g}, {d:g}].")
            coordinates = f"{'x':>14} {'y':>14}"
        report.append(
            f"{'Метод':<24} {'Итерации':>9} {coordinates} {'Невязка':>12} {'Оценка ошибки':>14}"
        )
        for name, (point, k, error) in solve_problem(problem):
            values = " ".join(f"{value:14.10f}" for value in np.atleast_1d(point))
            residual = max_norm(problem.equation(point))
            report.append(f"{name:<24} {k:>9} {values} {residual:>12.4e} {error:>14.4e}")
        report.append("")

    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    text = "\n".join(report)
    (directory / "report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
