import csv

from experiment import ATOL, RTOL
from iterative import norm


def save_results(rhs, results, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "solutions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["i"] + [result.key for result in results])
        for i in range(len(rhs)):
            row = [result.solution[i] if result.solution is not None else "" for result in results]
            writer.writerow([i + 1] + row)

    tolerance = max(ATOL, RTOL * norm(rhs))
    report = [
        f"II.10.5. Решение СЛАУ из system.txt, n = {len(rhs)}.",
        "Начальное приближение для итерационных методов — нулевой вектор.",
        f"Остановка при ||b − Ax||₂ ≤ {tolerance:.3e}.",
        "Градиентный спуск минимизирует ||Ax − b||₂² / 2.",
        "Метод сопряжённых градиентов применяется к нормальной системе",
        "AᵀAx = Aᵀb (CGNR), поэтому подходит для несимметричного варианта о.",
        "",
        f"{'Метод':<38} {'Итерации':>9} {'||b − Ax||₂':>14}  Статус",
    ]
    for result in results:
        iterations = str(len(result.history) - 1) if result.history else "—"
        report.append(
            f"{result.name:<38} {iterations:>9} {result.residual:>14.6e}  {result.status}"
        )
    text = "\n".join(report) + "\n"
    (directory / "report.txt").write_text(text, encoding="utf-8")
    print(text, end="")
