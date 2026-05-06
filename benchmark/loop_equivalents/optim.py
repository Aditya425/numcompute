from typing import Callable


def grad_loop(
    f: Callable[[list], float],
    x: list,
    h: float = 1e-5,
    method: str = 'central'
) -> list:
    """
    Loop-based gradient approximation using finite differences.
    Works on Python lists.
    """

    n = len(x)
    gradients = [0.0] * n

    # Precompute f(x) for forward method
    f_x = f(x) if method == 'forward' else 0.0

    for i in range(n):
        # Copy x manually
        x_shifted = x.copy()
        x_shifted[i] += h

        if method == 'central':
            x_shifted_back = x.copy()
            x_shifted_back[i] -= h

            gradients[i] = (
                f(x_shifted) - f(x_shifted_back)
            ) / (2 * h)

        else:  # forward
            gradients[i] = (
                f(x_shifted) - f_x
            ) / h

    return gradients


def jacobian_loop(
    F: Callable[[list], list],
    x: list,
    h: float = 1e-5,
    method: str = 'central'
) -> list:
    """
    Loop-based Jacobian approximation using finite differences.
    Works on Python lists (no NumPy).
    """

    # Evaluate F(x)
    F_x = F(x)

    m = len(F_x)  # outputs
    n = len(x)    # inputs

    # Initialize Jacobian (m x n matrix)
    J = [[0.0 for _ in range(n)] for _ in range(m)]

    for i in range(n):
        # Create shifted vectors
        x_forward = x.copy()
        x_forward[i] += h

        if method == 'central':
            x_backward = x.copy()
            x_backward[i] -= h

            F_forward = F(x_forward)
            F_backward = F(x_backward)

            for j in range(m):
                J[j][i] = (F_forward[j] - F_backward[j]) / (2 * h)

        else:  # forward
            F_forward = F(x_forward)

            for j in range(m):
                J[j][i] = (F_forward[j] - F_x[j]) / h

    return J


def sample_scalar_function_loop(x) -> int | float:
    sum = 0
    for i in x:
        sum += i ** 2
    return sum


def sample_vector_function_loop(x) -> list:
    def sumSqr(x):
        sum = 0
        for el in x:
            sum += el ** 2
        return sum

    def sumHalve(x):
        sum = 0
        for el in x:
            sum += el / 2
        return sum

    n = 3
    out = []
    for i in range(n):
        if i == 0:
            out.append(sumSqr(x))
        elif i == 1:
            out.append(sumHalve(x))
        else:
            out.append(5)
    return out
