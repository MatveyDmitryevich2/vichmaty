from pathlib import Path

import matplotlib.pyplot as plt

from experiment import read_system, solve_system
from output import save_results
from plotting import plot_convergence


def main():
    root = Path(__file__).resolve().parent
    directory = root / "results"
    matrix, rhs = read_system(root / "system.txt")
    results = solve_system(matrix, rhs)
    save_results(rhs, results, directory)
    plot_convergence(results, directory)
    plt.show()


if __name__ == "__main__":
    main()
