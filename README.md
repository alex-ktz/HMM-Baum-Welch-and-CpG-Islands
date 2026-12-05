# Hidden Markov Models: Baum–Welch EM and CpG Island Detection

Two hidden Markov model projects: unsupervised parameter learning with Baum–Welch, and supervised CpG island annotation with Viterbi decoding.

## Baum–Welch EM on a two-coin HMM (`coin-hmm-baum-welch/`)

200 sequences of 50 coin tosses (`data/q_coins.seq.fa`) are produced by a hidden
two-state (fair / loaded) process. `baum_welch.py` learns the transition and emission
matrices with Baum–Welch.

```bash
python coin-hmm-baum-welch/baum_welch.py                      # 500 iterations, random init
python coin-hmm-baum-welch/baum_welch.py --seed 1 --tol 1e-9  # reproducible, stop when converged
python coin-hmm-baum-welch/baum_welch.py --restarts 10        # keep the best of 10 random inits
python coin-hmm-baum-welch/make_plots.py                      # figures in coin-hmm-baum-welch/plots/
```

Folder layout:
- `plots/`: figures produced by `make_plots.py` (`plots/cache/` holds the saved training runs)
- `plots/early-versions/`: earlier drafts of the figures, including three single-run
  convergence curves from different random initializations
- `results/`: terminal output (learned parameters, 10 runs at 150 vs 500 iterations)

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

## CpG island annotation (`cpg-island-hmm/`)

An 8-state HMM (A+ C+ G+ T+ inside an island, A− C− G− T− outside), trained by
counting on the labelled data, then decoded with Viterbi.

```bash
python cpg-island-hmm/annotate_cpg.py --fasta_path input.fa --output_file predictions.fa.gz
python cpg-island-hmm/annotate_cpg.py --validate       # 80/20 validation report and sweeps
```

Two refinements chosen on the validation set:
- **Switch scale 7**: transitions between `+` and `−` states are made 7× more likely
  than the maximum-likelihood estimate, which stops islands spreading into GC-rich flanks.
- **Keep the longest island**: each training sequence holds exactly one island.

## Requirements

```bash
pip install -r requirements.txt
```
