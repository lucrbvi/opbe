"""On-policy behavior elicitation, then the steering vectors its replies give, set against each other at equal damage:
opbe.search, opbe.vectors, opbe.compare.

GRNA itself, which ranks a model's neurons by their difference times their gradient and steers the first of them, is
at the git tag grna-v1 with its monitors and its ablations. It is set aside, not refuted. On Qwen3.5-9B, at a damage of
0.03 nats a token, its 1,000 neurons gain, against the gradient vector: on sycophancy 6.0 against 7.1 nats turned off
and 2.9 against 4.3 on; on planted instructions 3.6 against -0.2 and 6.2 against 1.7; on creatures 1.8 against 4.7 and
1.0 against 1.5. Planted instructions, the behaviour closest to an agent's, are where to take it up again. Its runs
are in data/circuits, and read with that tag's code:

    git worktree add ../grna-v1 grna-v1"""
