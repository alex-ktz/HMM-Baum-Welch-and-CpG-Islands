# Computational Biology – Exercise 2: EM and CpG islands

Two hidden Markov model tasks.

## Part 1: Baum–Welch EM on a two-coin HMM (`part1/`)

200 sequences of 50 coin tosses (`data/q_coins.seq.fa`) are produced by a hidden
two-state (fair / loaded) process. `q_em.py` learns the transition and emission
matrices with Baum–Welch.

```bash
python part1/q_em.py                          # 500 iterations, random init
python part1/q_em.py --seed 1 --tol 1e-9      # reproducible, stop when converged
python part1/q_em.py --restarts 10            # keep the best of 10 random inits
python part1/make_plots.py                    # figures in part1/plots/
```

Implementation notes:
- Training uses **scaled** forward–backward (Rabiner), so it never underflows on long
  sequences; the unscaled `forward` / `backward` are kept for reference and checked
  to give the same posteriors.
- Sequences of equal length are processed as one NumPy batch, and the inner loops are
  vectorized: 60 iterations take ~0.5 s instead of ~3 min, with identical results.
- `log_likelihoods[i]` is the total log-likelihood *before* the update of iteration `i`.

Typical result (best log-likelihood ≈ −6467.98):

```
Transition            Emission (H, T)
[[0.777 0.223]        [[0.926 0.074]
 [0.094 0.906]]        [0.501 0.499]]
```

## Part 2: CpG island annotation (`part2/`)

An 8-state HMM (A+ C+ G+ T+ inside an island, A− C− G− T− outside), trained by
counting on the labelled data, then decoded with Viterbi.

```bash
python part2/annotate_cpg.py --fasta_path input.fa --output_file predictions.fa.gz
python part2/annotate_cpg.py --validate       # 80/20 validation report and sweeps
```

Two refinements chosen on the validation set:
- **Switch scale 7**: transitions between `+` and `−` states are made 7× more likely
  than the maximum-likelihood estimate, which stops islands spreading into GC-rich flanks.
- **Keep the longest island**: each training sequence holds exactly one island.

## Requirements

```bash
pip install -r requirements.txt
```
