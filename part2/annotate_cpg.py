from Bio import SeqIO  # pip install biopython
import argparse
import gzip
import os
import re
import time
import numpy as np

# =====================================================
#                 MODEL STRUCTURE
# =====================================================
# 8 hidden states: one per (nucleotide, inside/outside island).
#   index 0-3 : A+ C+ G+ T+   (inside a CpG island, label 'C')
#   index 4-7 : A- C- G- T-   (outside,             label 'N')
# Each state emits exactly its own nucleotide, so the TRANSITIONS between states capture
# which nucleotide follows which (e.g. C+ -> G+ is common, C- -> G- is rare).
BASES = "ACGT"
STATE_NAMES = [b + "+" for b in BASES] + [b + "-" for b in BASES]
N_STATES = len(STATE_NAMES)
STATE_BASE = np.tile(np.arange(4), 2)                  # nucleotide emitted by each state
STATE_ISLAND = np.arange(N_STATES) < 4                 # True for the '+' states

_BASE_LUT = np.full(256, -1, dtype=np.int64)           # byte -> base index (-1 = unknown, e.g. 'N')
for _i, _b in enumerate(BASES):
    _BASE_LUT[ord(_b)] = _i
    _BASE_LUT[ord(_b.lower())] = _i

PSEUDOCOUNT = 1.0     # add-one smoothing: no probability is ever exactly 0

# Chosen on the validation set (see --validate):
#   SWITCH_SCALE = 7     switching in/out of an island is made 7x cheaper than the MLE,
#                        which stops islands from over-extending into GC-rich flanks.
#   Only the longest predicted island is kept (every sequence contains exactly one).
SWITCH_SCALE = 7.0


# =====================================================
#                 DATA HANDLING
# =====================================================
def parse_fasta_file(file_path: str):
    """
    Parses a FASTA file (plain or gzipped) and returns a mapping of sequence identifiers to nucleotide sequences.

    Parameters:
        file_path (str): The path to the FASTA file.

    Returns:
        dict: A dictionary with sequence IDs as keys and DNA sequences as values.
    """
    sequences = {}
    opener = gzip.open if file_path.endswith('.gz') else open
    with opener(file_path, 'rt') as file_handle:
        for record in SeqIO.parse(file_handle, "fasta"):
            if record.id in sequences:
                raise ValueError(f"Duplicate sequence ID in {file_path}: {record.id}")
            sequences[record.id] = str(record.seq)
    return sequences


def prepare_training_data(sequence_file: str, label_file: str):
    """
    Aligns nucleotide sequences with corresponding labels to create a training dataset.

    Parameters:
        sequence_file (str): Path to the FASTA file containing sequences.
        label_file (str): Path to the FASTA file containing labels.

    Returns:
        list[tuple[str, str]]: A list of tuples where each tuple contains a DNA sequence and its label.
    """
    sequences = parse_fasta_file(sequence_file)
    labels = parse_fasta_file(label_file)

    if sequences.keys() != labels.keys():
        raise ValueError("Mismatch between sequence IDs and label IDs in the provided files.")

    for seq_id in sequences:
        if len(sequences[seq_id]) != len(labels[seq_id]):
            raise ValueError(f"Sequence and label lengths differ for {seq_id}.")

    return [(sequences[seq_id], labels[seq_id]) for seq_id in sequences]


def split_data(data, val_fraction=0.2, seed=0):
    """
    Randomly splits the data into a training set and a validation set (by whole sequences).

    Returns:
        tuple[list, list]: (train_data, val_data)
    """
    order = np.random.default_rng(seed).permutation(len(data))
    n_val = int(round(len(data) * val_fraction))
    return [data[i] for i in order[n_val:]], [data[i] for i in order[:n_val]]


def bases_to_index(sequence):
    """'ACGTN' -> [0, 1, 2, 3, -1]  (unknown bases become -1)."""
    return _BASE_LUT[np.frombuffer(sequence.encode(), dtype=np.uint8)]


def is_island_label(labels):
    """'NNCCN' -> [False, False, True, True, False]"""
    return np.frombuffer(labels.encode(), dtype=np.uint8) == ord("C")


# =====================================================
#                 TRAINING
# =====================================================
def apply_switch_scale(transition, scale):
    """
    Multiplies every transition between a '+' and a '-' state by `scale`, then renormalizes
    the rows. scale > 1 makes switching cheaper: the model leaves an island sooner, so
    predicted islands get shorter. scale = 1 leaves the matrix unchanged.
    """
    crossing = STATE_ISLAND[:, None] != STATE_ISLAND[None, :]
    scaled = np.where(crossing, transition * scale, transition)
    return scaled / scaled.sum(axis=1, keepdims=True)


def train_classifier(training_data, switch_scale=SWITCH_SCALE):
    """
    Trains the 8-state CpG HMM by maximum likelihood (counting).

    The labels give the true hidden path of every training sequence, so no EM is needed:
        P(k -> l)  = count(k -> l) / count(k -> anything)
        P(start k) = count(sequences starting in k) / number of sequences
    A pseudocount of 1 is added to every count so no probability is 0.

    Parameters:
        training_data (list[tuple[str, str]]): sequences and their labels.
        switch_scale (float): see apply_switch_scale (1 = plain MLE).

    Returns:
        dict: the trained model: the MLE probabilities, and the log matrices used by Viterbi
              (log_transition already includes the switch scale).
    """
    # create array fill of 1 because 0 can mess the data
    transition_counts = np.full((N_STATES, N_STATES), PSEUDOCOUNT)
    initial_counts = np.full(N_STATES, PSEUDOCOUNT)

    for sequence, labels in training_data:
        # base get their numeral value 0-7 A+ C+ G+ T+ (inside a CpG island, label 'C') A- C- G- T- (outside,label 'N') if there is an N it get -1 and is skipped later
        bases = bases_to_index(sequence)
        states = np.where(bases >= 0, bases + 4 * ~is_island_label(labels), -1)

        # update the initial count after checking there is no N
        known = states[states >= 0]
        if len(known):
            initial_counts[known[0]] += 1

        # add 1 to the transition count of every known pair
        prev, nxt = states[:-1], states[1:]
        ok = (prev >= 0) & (nxt >= 0)
        np.add.at(transition_counts, (prev[ok], nxt[ok]), 1)

    # normalize rows by dividing by total
    transition = transition_counts / transition_counts.sum(axis=1, keepdims=True)
    initial = initial_counts / initial_counts.sum()

    return {
        "initial": initial,
        "transition": transition,
        "log_initial": np.log(initial),
        #the switch scale make a transition between an cpg island to not island cheaper so the algorithme don't make to long island
        "log_transition": np.log(apply_switch_scale(transition, switch_scale)),
    }


def print_model(model):
    """Prints the learned (MLE) transition matrix in a readable table."""
    print("Learned transition matrix (MLE, row = from, column = to):")
    print("      " + " ".join(f"{s:>5}" for s in STATE_NAMES))
    for s, row in zip(STATE_NAMES, model["transition"]):
        print(f"{s:>5} " + " ".join(f"{v:5.3f}" for v in row))


# =====================================================
#                 DECODING (VITERBI)
# =====================================================
def viterbi(log_initial, log_transition, sequence):
    """
    Most likely state path for a sequence (Viterbi algorithm, in log-space).

        V[0, l] = log initial[l] + log e_l(x_0)
        V[t, l] = max_k ( V[t-1, k] + log tau[k, l] ) + log e_l(x_t)

    Same table-filling as the forward algorithm, but with MAX instead of SUM, and we remember
    which k gave the max (the back-pointer) to rebuild the path at the end.

    Emissions: each state emits only its own nucleotide, so at a 'G' only G+ and G- are
    possible (log 1 = 0) and all others are impossible (-inf). An unknown base allows all.

    Returns:
        np.ndarray of ints: the best state index at each position.
    """
    if len(sequence) == 0:
        return np.empty(0, dtype=int)

    #starting the emission matrice into -inf for impossible transition (c->G+) and 0 for possible (T->T+)
    bases = bases_to_index(sequence)
    log_e = np.where(STATE_BASE[None, :] == bases[:, None], 0.0, -np.inf)
    log_e[bases < 0] = 0.0

#starting the backward pointer matrice matrice
    T = len(sequence)
    cols = np.arange(N_STATES)
    V = np.empty((T, N_STATES))
    back = np.zeros((T, N_STATES), dtype=np.int8)

    #filling of the viterbi table and keeping backtrack record
    V[0] = log_initial + log_e[0]
    for t in range(1, T):
        scores = V[t - 1][:, None] + log_transition
        back[t] = np.argmax(scores, axis=0)
        V[t] = scores[back[t], cols] + log_e[t]

    # trace back from the best final state
    path = np.empty(T, dtype=int)
    path[-1] = np.argmax(V[-1])
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def keep_longest_island(annotation):
    """If several islands were predicted, keep only the longest one."""
    # if 0 or 1 island is found return as it is if more than one island is found return the longest ont and the rest becom 'N'
    runs = [m.span() for m in re.finditer("C+", annotation)]
    if len(runs) <= 1:
        return annotation
    start, end = max(runs, key=lambda r: r[1] - r[0])
    return "N" * start + "C" * (end - start) + "N" * (len(annotation) - end)


def annotate_sequence(model, sequence, one_island=True):
    """
    Annotates a DNA sequence with CpG island predictions.

    1. Viterbi gives the best state path; '+' states -> 'C', '-' states -> 'N'.
    2. Keep only the longest predicted island (if one_island).

    Parameters:
        model (dict): The trained model from train_classifier.
        sequence (str): A DNA sequence to be annotated.
        one_island (bool): keep only the longest predicted island.

    Returns:
        str: A string of annotations, where 'C' marks a CpG island region and 'N' denotes non-CpG regions.
    """

    path = viterbi(model["log_initial"], model["log_transition"], sequence)
    annotation = "".join(np.where(STATE_ISLAND[path], "C", "N"))
    return keep_longest_island(annotation) if one_island else annotation


def annotate_fasta_file(model, input_path, output_path):
    """
    Annotates all sequences in a FASTA file with CpG island predictions.

    Parameters:
        model (object): A trained classifier model.
        input_path (str): Path to the input FASTA file.
        output_path (str): Path to the output FASTA file where annotations will be saved.

    Writes:
        A gzipped FASTA file containing predicted annotations for each input sequence.
    """
    sequences = parse_fasta_file(input_path)

    with gzip.open(output_path, 'wt') as gzipped_file:
        for seq_id, sequence in sequences.items():
            annotation = annotate_sequence(model, sequence)
            gzipped_file.write(f">{seq_id}\n{annotation}\n")


# =====================================================
#                 EVALUATION (development only)
# =====================================================
def evaluate(predictions, true_labels):
    """
    Per-base scores for the 'C' (island) label, over all sequences together.

    Accuracy alone is misleading: only ~16% of bases are in islands, so predicting 'N'
    everywhere already gives ~84% accuracy. Precision, recall and F1 for 'C' show how
    well the islands themselves are found.
    """
    p = is_island_label("".join(predictions))
    t = is_island_label("".join(true_labels))
    tp, fp, fn = np.sum(p & t), np.sum(p & ~t), np.sum(~p & t)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": np.mean(p == t), "precision": precision, "recall": recall, "f1": f1}


def run_validation(training_data):
    """Trains on 80% of the data and compares model variants on the other 20%."""
    train_data, val_data = split_data(training_data)
    val_seqs = [s for s, _ in val_data]
    val_labels = [l for _, l in val_data]
    print(f"Train: {len(train_data)} sequences, validation: {len(val_data)} sequences\n")

    def report(name, predictions, seconds=None):
        r = evaluate(predictions, val_labels)
        no_island = sum("C" not in p for p in predictions)
        extra = f"   ({seconds:.1f}s)" if seconds is not None else ""
        print(f"{name:38s} acc {r['accuracy']:.3f}  prec {r['precision']:.3f}  rec {r['recall']:.3f}"
              f"  F1 {r['f1']:.3f}  no island: {no_island:3d}{extra}")

    def run(name, switch_scale, one_island=True):
        t0 = time.time()
        model = train_classifier(train_data, switch_scale=switch_scale)
        preds = [annotate_sequence(model, s, one_island=one_island) for s in val_seqs]
        report(name, preds, time.time() - t0)

    print_model(train_classifier(train_data))

    print("\n--- baselines ---")
    report("all 'N'", ["N" * len(s) for s in val_seqs])
    report("skeleton (C if base is C)", ["".join("C" if b == "C" else "N" for b in s) for s in val_seqs])

    print("\n--- improvements, one at a time ---")
    run("8-state (plain MLE)", 1.0, one_island=False)
    run(f"+ switch scale {SWITCH_SCALE:g}", SWITCH_SCALE, one_island=False)
    run("+ keep longest island (final)", SWITCH_SCALE)

    print("\n--- switch_scale sweep (final pipeline) ---")
    for scale in [3.0, 5.0, 7.0, 10.0, 14.0]:
        run(f"switch scale {scale:g}", scale)


# =====================================================
#                 MAIN
# =====================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Annotate CpG islands with an 8-state HMM")
    parser.add_argument("--fasta_path", type=str, help="input FASTA (plain or .gz)")
    parser.add_argument("--output_file", type=str, help="output annotations (gzipped FASTA)")
    parser.add_argument("--validate", action="store_true", help="development: 80/20 validation report")

    args = parser.parse_args()
    if not args.validate and not (args.fasta_path and args.output_file):
        parser.error("--fasta_path and --output_file are required (or use --validate)")

    # Training data lives next to this script, so it works from any working directory
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    training_sequences_path = os.path.join(data_dir, "CpG-islands.2K.seq.fa")
    training_labels_path = os.path.join(data_dir, "CpG-islands.2K.lbl.fa")

    # Prepare training data
    training_data = prepare_training_data(training_sequences_path, training_labels_path)

    if args.validate:
        run_validation(training_data)
    else:
        # Final mode: train on all the data, then annotate the input file
        classifier = train_classifier(training_data)
        annotate_fasta_file(classifier, args.fasta_path, args.output_file)
