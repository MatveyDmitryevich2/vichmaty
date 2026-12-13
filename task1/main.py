from pathlib import Path

import matplotlib.pyplot as plt

from functions import FUNCTIONS
from methods import METHODS


STEPS = [2 / 2**n for n in range(1, 22)]
STYLES = ("o-", "s--", "^:", "D-.", "x-")


def plot_errors(x, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, formula, f, derivative in FUNCTIONS:
        exact = derivative(x)
        figure, axes = plt.subplots(layout="constrained")
        for (label, method), style in zip(METHODS, STYLES):
            errors = [abs(method(f, x, h) - exact) for h in STEPS]
            axes.plot(STEPS, errors, style, markersize=4, markerfacecolor="none", label=label)

        axes.set_xscale("log")
        axes.set_yscale("log", nonpositive="mask")
        axes.set_title(rf"$f(x)={formula},\quad x={x:g}$")
        axes.set_xlabel("Шаг h")
        axes.set_ylabel("Абсолютная погрешность производной")
        axes.grid(which="major", alpha=0.3)
        axes.legend()
        figure.savefig(directory / f"{name}.png", dpi=160)


def main():
    directory = Path(__file__).resolve().parent / "results" / "figures"
    plot_errors(x=1.0, directory=directory)
    plt.show()


if __name__ == "__main__":
    main()
