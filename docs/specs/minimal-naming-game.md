# Minimal naming game

Source: A. Baronchelli, M. Felici, E. Caglioti, V. Loreto, L. Steels, "Sharp transition towards
shared vocabularies in multi-agent systems", J. Stat. Mech. (2006) P06014,
[arXiv:physics/0509075](https://arxiv.org/abs/physics/0509075). Section numbers refer to it.

## Rules (Section 2)

- N agents, one object. Every agent starts with an empty inventory.
- At each step two agents are picked at random; one is the speaker, the other the hearer.
- The speaker says a word from its inventory. If the inventory is empty, it first invents one.
- Success (the hearer has the word): both keep only that word.
- Failure: the hearer adds the word.

## Choices the paper does not state (ours)

- A speaker with several words picks one uniformly at random.
- Invented words are never repeated (a counter), as the paper ignores homonymy.
- An invented word stays in the speaker's inventory. The paper's early-phase relation
  N_w(t) = 2t requires it.

## Reproduction check (Section 3, Figures 2 and 3)

Fixed before the first run: N = 128, 256, 512, 1024, 2048; 100 runs each; master seed 0.
The paper states no population sizes or run counts for its scaling figure, so these and
the tolerances are ours.

Per run: N_w(t) is the total number of words held, N_d(t) the number of different words,
t_max the first step at which N_w peaks, t_conv the step at which all agents hold the same
single word. Values are means over runs.

| check | passes if |
| --- | --- |
| Peak of N_d | within 5 % of N/2, at every N |
| Early phase, t = N // 50 | N_w within 5 % of 2t and N_d within 5 % of t, at every N |
| t_max against N | exponent of a log-log least-squares fit in 1.5 ± 0.1 |
| t_conv against N | the same |
| Peak N_w against N | the same |

The paper's exponents are asymptotic, and it reports oscillating corrections in t_conv / t_max
(Section 3), so a miss at these sizes would be reported as a miss, not tuned away.
