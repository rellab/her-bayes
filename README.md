# Bayesian estimation for hyper-Erlang software reliability models

Programs and results for the paper "Bayesian Estimation for Hyper-Erlang Software Reliability Models with Fault Time and Grouped Data" (H. Okamura and T. Dohi, submitted).

## Contents

- `reproduce/`: programs. Run them in this directory.
  - `her_nuts.py`: MCMC (NUTS in NumPyro) for fault time data
  - `her_robust.py`: ML, MAP, parametric bootstrap and VB for fault time data
  - `her_group.py`, `her_group_run.py`: all the methods for grouped data
  - `her_std.py`: marginal likelihood by the adaptive cubature in SciPy
  - `her_group_check.py`: check of the grouped-data programs (arguments `a` and `nuts`; outputs in `results/her_group_check_*.txt`)
  - `her_review.py`, `her_review2.py`, `her_review3.py`: checks in Appendix B
  - `her_ref.py`, `her_fast.py`, `her_split.py`, `her_bayes.py`, `srm_bayes.py`, `her_between.py`, `her_between_timing.py`: modules used by the above
  - `data/musa/`: fault data of 16 systems, copied from https://github.com/SwReliab/SoftwareFaultData (see `SOURCE.txt`)
  - `results/`: the results reported in the paper (one JSON record per line)
- `paper/manuscript/make_tables.py`: makes the tables, figures and numbers in the paper from `reproduce/results/`

In the programs, `i` denotes VB-N, `iii` denotes VB-C, `pb` denotes the bootstrap and `nuts` denotes MCMC. Comments in the programs are in Japanese.

## Environment

Python 3.12. `pip install -r requirements-numpyro.txt`

## Tables and figures

    cd paper/manuscript
    python make_tables.py

## Experiments

Move the files in `reproduce/results/` to another place first, and create an empty `reproduce/results/`. `N` is the number of processes.

    cd reproduce
    python her_robust.py real N        # also: synth N, timeR, timeS
    python her_nuts.py fix N           # also: synth N, new N, many
    python her_group_run.py base real N   # also: base synth N, base many N
    python her_group_run.py nuts real N   # also: nuts synth N, nuts many N
    python her_std.py quad N           # also: nuts

The programs were written with a generative AI tool (Claude Code).

## License

The programs are distributed under the MIT License. The fault data in `reproduce/data/musa/` come from https://github.com/SwReliab/SoftwareFaultData.
