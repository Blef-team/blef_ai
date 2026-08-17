"""Turning arrays of beliefs into something to sample from."""


def normalise(arr):
    total = sum(arr)
    if total:
        return [i / total for i in arr]
    return arr


def elementwise_mul(first_array, second_array):
    return [a * b for a, b in zip(first_array, second_array)]


def blend(unconditional, conditional, weight):
    """Mix a conditional belief into an unconditional one. A missing conditional
    leaves the unconditional belief as it stands."""
    if conditional is None or weight <= 0.0:
        return list(unconditional)
    return [(1.0 - weight) * u + weight * c for u, c in zip(unconditional, conditional)]
