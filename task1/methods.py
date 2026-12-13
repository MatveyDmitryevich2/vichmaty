def forward(f, x, h):
    return (f(x + h) - f(x)) / h


def backward(f, x, h):
    return (f(x) - f(x - h)) / h


def centered(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


def fourth_order(f, x, h):
    return (4.0 / 3.0) * centered(f, x, h) - (1.0 / 3.0) * centered(f, x, 2.0 * h)


def sixth_order(f, x, h):
    return (
        (3.0 / 2.0) * centered(f, x, h)
        - (3.0 / 5.0) * centered(f, x, 2.0 * h)
        + (1.0 / 10.0) * centered(f, x, 3.0 * h)
    )


METHODS = (
    ("Правая, $O(h)$", forward),
    ("Левая, $O(h)$", backward),
    ("Центральная, $O(h^2)$", centered),
    ("Формула 4, $O(h^4)$", fourth_order),
    ("Формула 5, $O(h^6)$", sixth_order),
)
