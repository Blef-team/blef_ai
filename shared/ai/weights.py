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


def by_category(weights, ranges, terms):
    """Re-weight so a category is worth the claim it would produce, not the number of
    claims it holds.

    Naming a set straight off the ladder makes a category as attractive as the sum of
    its members, so on a forty-card deck the ninety full houses outdraw the four
    flushes on size alone, however good the four are. Committing to a category first
    asks a different question — what is the claim I would end up making here worth —
    and that is an expectation over the sets inside it, scored by the same terms and
    the same exponents a single set is scored by. Size then earns nothing on its own:
    a wide category wins only where the claim it produces is genuinely better, which
    it often is, and the part that was arithmetic drops out.

    `terms` are the (vector, exponent) pairs the per-set weight was built from. A
    category holding one live set comes out at exactly that set's weight, so nothing
    moves where there was nothing to aggregate, and no terms leaves the ladder alone.
    """
    if not terms:
        return list(weights)
    out = list(weights)
    for start, end in ranges:
        block = out[start:end]
        total = sum(block)
        if total <= 0.0:
            continue
        score = 1.0
        for vector, exponent in terms:
            expected = sum(w * vector[i] for i, w in zip(range(start, end), block)) / total
            score *= expected ** exponent
        out[start:end] = [w * score / total for w in block]
    return normalise(out)


# Below this a "gap" is the difference between two numbers that are both zero.
# Not a dial: a probability difference this small is float noise, never a bluff.
NOISE = 1e-9


def deception(believable, believed, gamma, beta):
    """Claims the table would credit and this hand cannot back: credibility to the
    power `beta`, times the part of it our own cards do not account for, to the
    power `gamma`.

    The gap alone will not do, though it is the whole of the idea. Being an absolute
    difference it peaks where belief is nearest zero, and those are systematically
    the claims the table finds least likely as well, because public evidence and a
    hand overlap — where the table is convinced, our cards usually agree. Maximising
    the difference therefore drifts towards lies nobody believes, which are not
    bluffs but gifts. The credibility term is what keeps a lie worth telling, and it
    is the same plausibility prior the believing policy already weighs by.

    A claim our own cards support is not a bluff however good it looks to everybody
    else, so the gap is clamped at zero rather than allowed back in with its sign
    flipped by an even exponent.

    Normalising is scale-free, so a board where every claim is believed as much as
    the table credits it would otherwise yield a confident-looking distribution
    built from rounding error, landing on whatever is most impossible. Nothing
    survives the noise guard there, and the result is empty. How much of a lie is
    worth telling is not decided here.

    Both vectors must be struck out at the same floor. A claim zeroed for sitting
    beneath the bet floor is not one the table credits more than we do; it is one
    nobody should be making, and reading it as the widest gap on the board is how a
    bluffing policy ends up naming what everybody can already see.
    """
    gap = [max(0.0, out - own) for out, own in zip(believable, believed)]
    if max(gap, default=0.0) < NOISE:
        return [0.0] * len(gap)
    return normalise([(credible ** beta) * (g ** gamma)
                      for credible, g in zip(believable, gap)])
