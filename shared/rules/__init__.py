"""The rules, as the engine implements them.

Every game runs through here, powers or no powers: cards carry a class rather
than a bare rank, history is a stream of typed events, and a guess names the
wildcards backing it. Where a kind of power is switched off, the parts of this
that concern it simply find nothing to act on.

Anything that reasons about sets, hands or legality belongs here, so that the one
place to look when the engine's rules move is this package.
"""
