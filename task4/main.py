from pathlib import Path

from methods import cubic_spline, least_squares_line, newton_backward


YEARS = list(range(1910, 2001, 10))
POPULATION = [
    92_228_496, 106_021_537, 123_202_624, 132_164_569, 151_325_798,
    179_323_175, 203_211_926, 226_545_805, 248_709_873, 281_421_906,
]
FORECAST_YEAR = 2010
CENSUS_2010 = 308_745_538


def main():
    methods = (
        ("Многочлен Ньютона", newton_backward),
        ("Кубический сплайн", cubic_spline),
        ("МНК (прямая)", least_squares_line),
    )
    report = [
        "VI.9.29. Экстраполяция населения США по переписям 1910–2000 гг.",
        "Многочлен Ньютона степени 9 построен по всем десяти узлам.",
        "Так как производные на концах неизвестны, приняты естественные краевые условия",
        "S''(1910) = S''(2000) = 0. Для прогноза продолжен кубический участок 1990–2000 гг.",
        "Методом наименьших квадратов по всем десяти узлам построена прямая.",
        "",
        f"Перепись {FORECAST_YEAR} года — {CENSUS_2010:,} человек.".replace(",", " "),
        f"{'Метод':<20} {'Прогноз, чел.':>15} {'Абс. ошибка, чел.':>20}",
    ]
    results = []
    for name, method in methods:
        forecast = method(YEARS, POPULATION, FORECAST_YEAR)
        error = abs(forecast - CENSUS_2010)
        results.append((error, name))
        report.append(f"{name:<20} {forecast:>15,.0f} {error:>20,.0f}".replace(",", " "))
    _, best = min(results)
    report.append(f"Наименьшую абсолютную ошибку в {FORECAST_YEAR} году дал метод «{best}».")

    text = "\n".join(report) + "\n"
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    (directory / "report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
