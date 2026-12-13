These are my first, separate scripts. They are kept for transparency but should
not be compared with each other: the random/grid search script used a latency
limit of 100 (never active on this problem) while the Bayesian optimisation
script used 50, and their evaluation budgets differed. `../benchmark.py` fixes
both by using the same constraint, budget and seeds for every method.
