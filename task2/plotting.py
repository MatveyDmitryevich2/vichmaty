import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_convergence(results, directory):
    figure, axes = plt.subplots(figsize=(9, 6), layout="constrained")
    for result in results:
        if result.history:
            axes.plot(range(len(result.history)), result.history, marker=".", label=result.name)

    axes.set_yscale("log", nonpositive="mask")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_title("Сходимость итерационных методов")
    axes.set_xlabel("Номер итерации")
    axes.set_ylabel("Норма невязки ||b − Ax||₂")
    axes.grid(which="major", alpha=0.3)
    axes.legend()
    figure.savefig(directory / "convergence.png", dpi=160)
