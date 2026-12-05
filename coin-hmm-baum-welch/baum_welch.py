import argparse
import os
import numpy as np

# =====================================================
#                 FASTA SEQUENCE READER
# =====================================================
def read_fasta_sequences(path):
    """Reads FASTA sequences into a list of strings."""
    seqs = []
    with open(path) as f:
        current = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
            else:
                current.append(line)
        if current:
            seqs.append("".join(current))
    return seqs


# =====================================================
#                   HMM_EM CLASS
# =====================================================
class HMM_EM:
    def __init__(self, states, observations, verbose=True):
        self.states = states
        self.observations = observations

        N = len(states)
        M = len(observations)

        # -------------------------------------------------------
        # INITIALIZATIONS
        # -------------------------------------------------------
        # Initial state probabilities (fixed, not learned)
        self.initial = np.full(N, 1.0 / N)

        # Transition matrix: random rows, normalized to sum to 1
        self.transition = np.random.rand(N, N)
        self.transition = self.transition / self.transition.sum(axis=1, keepdims=True)

        # Emission matrix: random rows, normalized to sum to 1
        self.emission = np.random.rand(N, M)
        self.emission = self.emission / self.emission.sum(axis=1, keepdims=True)

        if verbose:
            print("\nInitial state distribution:\n", self.initial)
            print("\nTransition matrix:\n", self.transition)
            print("\nEmission matrix:\n", self.emission)

        # Observation -> index lookup
        self.obs_index = {o: i for i, o in enumerate(observations)}
        self.log_likelihoods = []

    def _encode(self, obs_seq):
        """'HTH' -> np.array([0, 1, 0])"""
        try:
            return np.array([self.obs_index[o] for o in obs_seq], dtype=int)
        except KeyError as e:
            raise ValueError(f"Unknown observation symbol {e.args[0]!r}") from None

    # =====================================================
    #                   FORWARD ALGORITHM
    # =====================================================
    def forward(self, obs_seq):
        """
        Compute forward probabilities alpha_t(i) = P(x_1..x_t, s_t = i).

            alpha_0(l) = initial(l) * e_l(x_0)
            alpha_t(l) = sum_k alpha_{t-1}(k) * tau(k, l) * e_l(x_t)

        Unscaled: fine for short sequences (here T = 50) but underflows for long ones.
        Training uses the scaled version (_forward_backward_scaled).

        Returns
        -------
        alpha : np.ndarray of shape (T, N)
        """
        obs = self._encode(obs_seq)
        T, N = len(obs), len(self.states)
        alpha = np.zeros((T, N))
        alpha[0] = self.initial * self.emission[:, obs[0]]
        for t in range(1, T):
            # vector form of: for each l, sum over the N ways to arrive in l
            alpha[t] = (alpha[t - 1] @ self.transition) * self.emission[:, obs[t]]
        return alpha

    # =====================================================
    #                   BACKWARD ALGORITHM
    # =====================================================
    def backward(self, obs_seq):
        """
        Compute backward probabilities beta_t(i) = P(x_{t+1}..x_T | s_t = i).

            beta_{T-1}(k) = 1
            beta_t(k)     = sum_l tau(k, l) * e_l(x_{t+1}) * beta_{t+1}(l)

        Returns
        -------
        beta : np.ndarray of shape (T, N)
        """
        obs = self._encode(obs_seq)
        T, N = len(obs), len(self.states)
        beta = np.zeros((T, N))
        beta[T - 1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = self.transition @ (self.emission[:, obs[t + 1]] * beta[t + 1])
        return beta

    # =====================================================
    #          SCALED FORWARD-BACKWARD (used in training)
    # =====================================================
    def _forward_backward_scaled(self, obs):
        """
        Forward-backward with per-step scaling (Rabiner), run on a whole batch of
        equal-length sequences at once. Every alpha row is normalized to sum to 1 and beta
        is divided by the same factors: same posteriors as the unscaled version, but it
        never underflows, whatever the sequence length.

        Parameters
        ----------
        obs : np.ndarray of shape (B, T) (or (T,) for a single sequence)

        Returns
        -------
        alpha_hat, beta_hat : (B, T, N)  alpha_hat * beta_hat is the posterior P(s_t | X).
        c : (B, T)  scaling factors; log P(X^b) = sum_t log c[b, t].
        E : (B, T, N)  E[b, t, l] = e_l(x^b_t).
        """
        obs = np.atleast_2d(obs)
        B, T = obs.shape
        N = len(self.states)
        E = self.emission.T[obs]
        alpha = np.empty((B, T, N))
        beta = np.empty((B, T, N))
        c = np.empty((B, T))

        a = self.initial * E[:, 0]
        c[:, 0] = a.sum(axis=1)
        alpha[:, 0] = a / c[:, 0, None]
        for t in range(1, T):
            a = (alpha[:, t - 1] @ self.transition) * E[:, t]
            c[:, t] = a.sum(axis=1)
            alpha[:, t] = a / c[:, t, None]

        beta[:, T - 1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[:, t] = (E[:, t + 1] * beta[:, t + 1]) @ self.transition.T / c[:, t + 1, None]

        return alpha, beta, c, E

    @staticmethod
    def _batches(encoded):
        """Groups encoded sequences by length -> list of (B, T) arrays."""
        by_len = {}
        for obs in encoded:
            by_len.setdefault(len(obs), []).append(obs)
        return [np.stack(group) for length, group in by_len.items() if length > 0]

    # =====================================================
    #                   BAUM-WELCH / EM
    # =====================================================
    def baum_welch(self, seqs, max_iter, tol=None):
        """
        Train the HMM using Baum-Welch EM.

        Parameters
        ----------
        seqs : list[str]
        max_iter : int
            maximum number of EM iterations.
        tol : float or None
            stop early once the log-likelihood improves by less than `tol`.
            None (default) always runs `max_iter` iterations.

        self.log_likelihoods[i] is sum_j log P(X^j | theta) for the parameters used in the
        E-step of iteration i (i.e. BEFORE the update of that iteration).

        Returns
        -------
        transition : np.ndarray
        emission : np.ndarray
        """
        N = len(self.states)
        M = len(self.observations)
        batches = self._batches([self._encode(s) for s in seqs])
        self.log_likelihoods = []

        for iteration in range(max_iter):
            expected_transitions = np.zeros((N, N))
            expected_emissions = np.zeros((N, M))
            total_log_likelihood = 0.0

            # ---------------- E-step ----------------
            for obs in batches:
                alpha, beta, c, E = self._forward_backward_scaled(obs)
                total_log_likelihood += np.log(c).sum()

                # expected transitions: sum_t alpha_{t-1}(k) tau(k,l) e_l(x_t) beta_t(l) / P(X)
                # (with scaled variables, 1/P(X) becomes 1/c_t)
                nxt = E[:, 1:] * beta[:, 1:] / c[:, 1:, None]
                expected_transitions += self.transition * np.einsum("btk,btl->kl", alpha[:, :-1], nxt)

                # expected emissions: posterior P(s_t = k | X), summed per observed symbol
                posterior = (alpha * beta).reshape(-1, N)
                np.add.at(expected_emissions.T, obs.ravel(), posterior)

            self.log_likelihoods.append(total_log_likelihood)

            # ---------------- M-step ----------------
            self.transition = expected_transitions / expected_transitions.sum(axis=1, keepdims=True)
            self.emission = expected_emissions / expected_emissions.sum(axis=1, keepdims=True)

            if (tol is not None and iteration > 0
                    and abs(self.log_likelihoods[-1] - self.log_likelihoods[-2]) < tol):
                break

        return self.transition, self.emission

    def log_likelihood(self, seqs):
        """sum_j log P(X^j | theta) under the current parameters."""
        batches = self._batches([self._encode(s) for s in seqs])
        return sum(np.log(self._forward_backward_scaled(b)[2]).sum() for b in batches)


# =============================================================
#                   MAIN PROGRAM (Student Entry Point)
# =============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baum-Welch EM for the two-coin HMM")
    parser.add_argument("--max_iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=None,
                        help="stop early when the log-likelihood gain is below this")
    parser.add_argument("--seed", type=int, default=None, help="random seed for the initialization")
    parser.add_argument("--restarts", type=int, default=1,
                        help="number of random restarts; the best final log-likelihood is kept")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    sequences = read_fasta_sequences(os.path.join(script_dir, "data", "q_coins.seq.fa"))

    if args.seed is not None:
        np.random.seed(args.seed)

    best = None
    for r in range(args.restarts):
        hmm = HMM_EM(states=["Fair", "Loaded"], observations=["H", "T"], verbose=args.restarts == 1)
        hmm.baum_welch(sequences, max_iter=args.max_iter, tol=args.tol)
        final_ll = hmm.log_likelihood(sequences)
        if args.restarts > 1:
            print(f"run {r + 1}: log-likelihood {final_ll:.6f}")
        if best is None or final_ll > best[0]:
            best = (final_ll, hmm)

    final_ll, hmm = best
    print("\nLearned Transition Matrix:")
    print(hmm.transition)
    print("\nLearned Emission Matrix:")
    print(hmm.emission)
    print("\nFinal log-likelihood:", final_ll)
