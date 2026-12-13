from random import Random


# Пары (узел, вес) квадратуры Гаусса на отрезке [-1, 1].
GAUSS_RULES = {
    2: (
        (-0.5773502691896258, 1.0),
        (0.5773502691896258, 1.0),
    ),
    3: (
        (-0.7745966692414834, 5 / 9),
        (0.0, 8 / 9),
        (0.7745966692414834, 5 / 9),
    ),
    4: (
        (-0.8611363115940526, 0.3478548451374539),
        (-0.3399810435848563, 0.6521451548625461),
        (0.3399810435848563, 0.6521451548625461),
        (0.8611363115940526, 0.3478548451374539),
    ),
}


def midpoint_rectangles(midpoint_values, h):
    """midpoint_values — значения функции в серединах отрезков ширины h."""
    return h * sum(midpoint_values)


def trapezoids(values, h):
    return h * ((values[0] + values[-1]) / 2 + sum(values[1:-1]))


def simpson(values, h):
    """Составная формула Симпсона для чётного числа отрезков."""
    odd_sum = sum(values[1:-1:2])
    even_sum = sum(values[2:-1:2])
    return h / 3 * (values[0] + 4 * odd_sum + 2 * even_sum + values[-1])


def gauss(f, a, b, n):
    middle = (a + b) / 2
    half_length = (b - a) / 2
    total = 0.0
    for node, weight in GAUSS_RULES[n]:
        total += weight * f(middle + half_length * node)
    return half_length * total


def monte_carlo(f, a, b, n, seed):
    """Оценка интеграла по среднему значению функции в случайных точках."""
    generator = Random(seed)
    total = sum(f(generator.uniform(a, b)) for _ in range(n))
    return (b - a) * total / n
