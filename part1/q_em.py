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
    def __init__(self, states, observations):
        self.states = states
        self.observations = observations

        N = len(states)
        M = len(observations)

        # -------------------------------------------------------
        # INITIALIZATIONS (kept exactly as you requested)
        # -------------------------------------------------------
        # Initial state probabilities
        self.initial = np.array([0.5, 0.5])

        # Transition matrix
        self.transition = np.random.rand(N, N)
        self.transition = self.transition / self.transition.sum(axis=1, keepdims=True)

        # Emission matrix
        self.emission = np.random.rand(N, M)
        self.emission = self.emission / self.emission.sum(axis=1, keepdims=True)

        # Print initialized parameters (for debugging)
        print("\nInitial state distribution:\n", self.initial)
        print("\nTransition matrix:\n", self.transition)
        print("\nEmission matrix:\n", self.emission)

        # Observation → index lookup
        self.obs_index = {o: i for i, o in enumerate(observations)}

    # =====================================================
    #                   FORWARD ALGORITHM
    # =====================================================
    def forward(self, obs_seq):
        """
        Compute forward probabilities α_t(i).

        Returns
        -------
        alpha : np.ndarray of shape (T, N)
        """
        #number of toss
        T = len(obs_seq)
        #number of hidden state
        N = len(self.states)

        # convert letter to number: "HTH" -> [0,1,0] with obs_index dictionary
        obs = [self.obs_index[o] for o in obs_seq]

        # make an 0 matrixe T*N
        alpha = np.zeros((T, N))

        # filling the first row (probability of starting in this position * emission(the probability we got the result given each state))
        alpha[0] = self.initial * self.emission[:, obs[0]]

        # filling the row t by summing the N way to arrive in this state from t-1 (probability to be in the other state * probability of changing state + probability to be in the same state * probability of staying in this state) and multiply the given value by the vector of probability to get this result given the hidden place
        for t in range(1, T):
            for l in range(N):
                came_from = np.sum(alpha[t - 1] * self.transition[:, l])
                alpha[t, l] = came_from * self.emission[l, obs[t]]

        return alpha

    # =====================================================
    #                   BACKWARD ALGORITHM
    # =====================================================
    def backward(self, obs_seq):
        """
        Compute backward probabilities β_t(i).

        Returns
        -------
        beta : np.ndarray of shape (T, N)
        """
        #same as in forward
        T = len(obs_seq)
        N = len(self.states)

        # Convert letters to numbers "HTH" -> [0,1,0]
        obs = [self.obs_index[o] for o in obs_seq]

        # 0 matrice T*N
        beta = np.zeros((T, N))

        #last row probability is 1
        beta[T - 1] = 1.0

        # filling the matrice backwardsby summing the N possible way to have the next result (transition from this state to state n * the probability to have this result given state n * the value of state n in t+1)
        for t in range(T - 2, -1, -1):
            for k in range(N):
                beta[t, k] = np.sum(self.transition[k, :] * self.emission[:, obs[t + 1]] * beta[t + 1])

        return beta

    # =====================================================
    #                   BAUM–WELCH / EM
    # =====================================================
    def baum_welch(self, seqs, max_iter):
        """
        Train the HMM using Baum–Welch EM.

        Returns
        -------
        transition : np.ndarray
        emission : np.ndarray
        """
        # number of state and observation
        N = len(self.states)
        M = len(self.observations)

        # creating a new array for the self likelihood
        self.log_likelihoods = []

        #at the beggining of each step reset to 0 the log likelihood and the 2 expected matrixes
        for iteration in range(max_iter):
            expected_transitions = np.zeros((N, N))
            expected_emissions = np.zeros((N, M))
            total_log_likelihood = 0.0

            # ---------------- E-step ----------------
            for seq in seqs:
                #letter to number (in a nparray) "HTH" -> np[0,1,0]
                obs = np.array([self.obs_index[o] for o in seq])
                T = len(obs)

                #using the forward and backward func we built
                alpha = self.forward(seq)
                beta = self.backward(seq)

                seq_likelihood = alpha[T - 1].sum()
                total_log_likelihood += np.log(seq_likelihood)

                #filling the expected transition matrice by the formula we learnt in class
                for i in range(1, T):
                    expected_transitions += (alpha[i - 1][:, None]* self.transition* (self.emission[:, obs[i]] * beta[i])[None, :]) / seq_likelihood

                #filling the expected expected matrice by the formula we learnt in class
                posterior = alpha * beta / seq_likelihood
                for x in range(M):
                    expected_emissions[:, x] += posterior[obs == x].sum(axis=0)
            
            #append the new value to the log likelihood list to see convergence
            self.log_likelihoods.append(total_log_likelihood)

            # ---------------- M-step ----------------
            # updating the transition and emission matrix and normalise so each sum by 1
            self.transition = expected_transitions / expected_transitions.sum(axis=1, keepdims=True)
            self.emission = expected_emissions / expected_emissions.sum(axis=1, keepdims=True)

        return self.transition, self.emission

# =============================================================
#                   MAIN PROGRAM (Student Entry Point)
# =============================================================
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sequences = read_fasta_sequences(os.path.join(script_dir, "data", "q_coins.seq.fa"))

    hmm = HMM_EM(
        states=["Fair", "Loaded"],
        observations=["H", "T"]
    )

    try:
        transition, emission = hmm.baum_welch(sequences, max_iter=500)

        print("\nLearned Transition Matrix:")
        print(transition)

        print("\nLearned Emission Matrix:")
        print(emission)

        print("\nFinal log-likelihood:", hmm.log_likelihoods[-1],)

    except NotImplementedError as e:
        print("Missing implementation:", e)
