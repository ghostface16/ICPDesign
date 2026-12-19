# ICPDesign

Design selective protein–protein interactions using evolutionary information, constrained sequence sampling and AlphaFold3 structural modelling

ICPDesign is a Python research toolkit for constrained protein–protein design. Give it an aligned MSA for a paired protein system, choose which interface residues may change, and optionally hold other positions to the reference sequence. The software learns residue preferences and pairwise couplings from the alignment, then samples and scores candidate sequences with using an original Hamiltonian Monte Carlo (HMC)/ Boltzmann-Dirichlet-Multinomial (BDM) workflow. This lets researchers explore selectively redesigned interacting protein pairs while preserving chosen parts of the complex.

See the [bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.03.10.710391v1.full).

## Install

Clone the repository and enter its directory:

```bash
git clone https://github.com/ghostface16/ICPDesign.git
cd ICPDesign
```

The default workflow uses CUDA. Install a PyTorch build compatible with your GPU using the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then install ICPDesign and its two undeclared direct imports:

```bash
python -m pip install biopython ipython
python -m pip install -e .
python -c "import torch; print(torch.cuda.is_available())"
```

The package also installs its declared dependencies, including ProDy. Biopython and IPython are imported by the code but are not listed in `setup.py`, so install them explicitly. Although `OPPI` has a `par=False` option, CUDA transfers also occur in downstream routines; CPU-only use is not reliably supported.

## How it works

The main interface is the `OPPI` wrapper, imported with `from ICPDesign import OPPI`. Initialize it with a paired, aligned MSA and the choices for the design: a reference row, mutable columns, and (optionally) constraint columns. The wrapper keeps those inputs and the run settings together and provides methods for feature calculation, fitting and sequence generation, parameter saving/loading, scoring, replica aggregation, diagnostics, and AlphaFold 3 input preparation.

During `HamiltonianMC()`, **Hamiltonian Monte Carlo (HMC)** proposes updates to the model's frequency and coupling parameters along simulated trajectories; a Metropolis–Hastings step accepts or rejects each proposal. At each step, the **Boltzmann–Dirichlet-multinomial (BDM)** sampler draws a batch of sequences by combining Boltzmann-weighted model terms with Dirichlet sampling over amino-acid states at the mutable positions. The sampled sequences contribute to the objective used to assess parameter proposals. After fitting, the same BDM sampler can generate additional sequences from saved parameters.

The wrapper workflow is:

1. **Set up the design:** load and inspect your paired MSA, select the reference, mutable sites, and any constraint sites.
2. **Build the model features:** `kronecker_matrix()` calculates residue frequencies and pairwise couplings from the MSA.
3. **Fit and sample:** `HamiltonianMC()` runs HMC parameter updates with BDM sequence sampling and returns sequences, diagnostics, and parameters.
4. **Explore candidates:** `Replica_sample()` draws additional sequences from saved parameters; `calc_energy_replica()` scores aligned sequences.
5. **Compare runs and prepare structures:** multi-replica and ensemble helpers combine chain outputs; `make_af3_json_multireplica()` prepares AF3 JSON inputs for the IL/ILRB example.

The notebook, [`ICPDesign_notebook.ipynb`](ICPDesign_notebook.ipynb), demonstrates this workflow for paired IL2/IL2RB and IL15/IL2RB alignments. The example alignments and AF3 template are not included.

## Quick start: single replica

Work through these steps in order. The example values are for wiring the workflow, not recommended production settings.

1. **Load the paired alignment and choose design sites.** All indices are zero-based. `ind_ref` selects a *row*: the complete reference sequence for the paired complex, including both concatenated chains. `q_ind` selects *columns to mutate* when generating sequences. `constraint_index` identifies the columns of the interaction partner that must remain fixed at the reference sequence in the constrained comparison; the remaining paired-MSA columns can come from the candidate. It therefore specifies which partner supplies the constrained reference region. These inputs are separate. For a concatenated alignment, a column number refers to its position in the full row—for example, if chain 2 starts at column 133, its first column is 133, not 0. Rows containing `X` are removed by the wrapper.

   ```python
   from pathlib import Path
   import numpy as np
   import prody as pr
   from ICPDesign import OPPI

   msa = pr.parseMSA("paired_alignment.fasta", aligned=True)
   mutable_columns = np.array([12, 15, 20])  # replace with your MSA columns
   reference_row = 0                          # row containing the reference concatenated sequence
   # Example only: in the notebook's IL2/IL2RB alignment, IL2RB starts at 133.
   # These full-alignment column indices define the fixed-reference region.
   constrained_columns = list(range(133, msa.numResidues()))
   run_dir = Path("results/run1")
   run_dir.mkdir(parents=True, exist_ok=True)
   ```

2. **Initialize the wrapper.** `num_uniform_random_sequences` sets how many baseline sequences the constructor generates when `random_msa_path=None`. These are made by randomly choosing amino acids at the mutable `q_ind` positions of the reference sequence; they provide the random-sequence baseline for the energy calculation, not designed candidates. ICPDesign samples 50,000 baseline sequences per HMC iteration, so the generated or supplied baseline must contain at least 50,000 sequences for this path. `n_seq_gen` is a different setting: it is the candidate-sequence batch size used during HMC.

   ```python
   oppi = OPPI(
       parsed_msa=msa,                         # aligned MSA
       q_ind=mutable_columns,                  # columns to mutate
       ind_ref=reference_row,                  # reference sequence in the MSA
       del_t=1e-5,                            # pseudo-time step
       steps_per_traj=10,                     # Hamiltonian integration steps per trajectory
       n_seq_gen=100,                         # candidate sequences per BDM draw
       N_training_samples=5,                   # HMC training trajectories
       T=2.0,                                  # pseudo-temperature
       lamda=1e-4,                             # L2 regularization parameter
       par=True,                               # parallel/GPU processing
       deletions=False,                        # allow only the 20 standard amino acids
       constraint=True,                        # enable constrained design
       constraint_index=constrained_columns,    # fixed reference columns
       random_msa_path=None,                   # generate a random MSA when None
       num_uniform_random_sequences=50000,
   )
   ```

3. **Build MSA features and run HMC.** `reduced=True` omits the coupling term between mutable sites and non-mutable sites. This is the recommended setting in the notebook; `reduced=False` is experimental.

   ```python
   # Calculate the reference-MSA residue frequencies and pairwise coupling features.
   features = oppi.kronecker_matrix()
   # Use the reduced model recommended by the notebook.
   reduced = True
   # Run HMC parameter updates; BDM sampling supplies sequences during the fit.
   result = oppi.HamiltonianMC(
       kronecker_matrix=features,
       reduced=reduced,
       minibatch_integration=False,
   )
   # Save the sequences returned by the HMC run as an aligned FASTA.
   pr.writeMSA(str(run_dir / "hmc_sequences.fasta"), pr.MSA(result[0]))

   # Extract the fitted frequency and coupling parameters.
   parameters = result[-2]
   # Save parameters and the learned probability matrix for later sampling.
   oppi.write_param(
       output_path_params=str(run_dir / "csg_parameters.npy"),
       reduced=reduced,
       frequencies_i=parameters[0],
       couplings_i=None,
       couplings_2_i=parameters[1],
       expected_proba_mat=result[-1],
   )
   ```

4. **Draw and score a bounded sample.** `bdm_sampling` is the number of candidate sequences requested from the BDM sampler. Set it explicitly; some method defaults request millions.

   ```python
   # Draw 500 candidate sequences using the saved HMC parameters.
   sample, energies = oppi.Replica_sample(
       where=str(run_dir),
       output_path=str(run_dir),
       reduced=reduced,
       generic_mutant_file_name="sample.fasta",
       kronecker_matrix=features,
       bdm_sampling=500,
       bdm_sample=True,
   )

   # Calculate model scores for the generated aligned sequences.
   scores, _ = oppi.calc_energy_replica(
       output_path_params=str(run_dir / "csg_parameters.npy"),
       kronecker_matrix_=features,
       reduced=reduced,
       chain=0,
       type_="generated",
       msa_path=str(run_dir / "sample.fasta"),
   )
   scores.to_csv(run_dir / "sample_scores.csv", index=False)
   ```

The score column is named `log_likelihood`, but notebook workflows sometimes negate it before ranking. Check the direction against reference sequences; it is not a calibrated binding probability.

## Multi-replica and ensemble workflows

Each replica is an individual HMC run with its own parameter trajectory and BDM-generated sequences. Running multiple replicas lets the workflow harness information across those independent runs: `Multi_replica_sample()` draws candidates from each replica, while `Ensemble_sample()` averages the saved frequency/coupling parameters and samples using the ensemble. The methods write per-replica or ensemble score tables so candidates and variability can be assessed across runs.

The wrapper expects each replica's parameters (including the probability matrix saved by HMC) at `chain_N/training_samples/csg_parameters.npy`. The helpers do not train or initialize the replica directories for you. The following example continues from Quick start: it reuses `msa`, the design indices, and the generated random baseline, then fits a fresh `OPPI` model for each chain.

```python
import random
from pathlib import Path

import numpy as np
import prody as pr
import torch
from ICPDesign import OPPI

root = Path("results/replicas")
root.mkdir(parents=True, exist_ok=True)
features = oppi.kronecker_matrix()  # same alignment and design sites for each chain
reduced = True
common = {
    "parsed_msa": msa,
    "q_ind": mutable_columns,
    "ind_ref": reference_row,
    "del_t": 1e-5,
    "steps_per_traj": 10,
    "n_seq_gen": 100,
    "N_training_samples": 5,
    "T": 2.0,
    "lamda": 1e-4,
    "par": True,
    "deletions": False,
    "constraint": True,
    "constraint_index": constrained_columns,
    # Reuse the same prepared baseline for comparable chains.
    "random_msa_path": "random_mutants/random_mutants.fasta",
}

for chain_id in range(1, 5):
    # Use distinct initial randomness for each run.
    random.seed(chain_id)
    np.random.seed(chain_id)
    torch.manual_seed(chain_id)
    torch.cuda.manual_seed_all(chain_id)

    chain_dir = root / f"chain_{chain_id}"
    training_dir = chain_dir / "training_samples"
    training_dir.mkdir(parents=True, exist_ok=True)

    replica = OPPI(**common)
    result = replica.HamiltonianMC(
        kronecker_matrix=features,
        reduced=reduced,
        minibatch_integration=False,
    )
    parameters = result[-2]
    replica.write_param(
        output_path_params=str(training_dir / "csg_parameters.npy"),
        reduced=reduced,
        frequencies_i=parameters[0],
        couplings_i=None,
        couplings_2_i=parameters[1],
        expected_proba_mat=result[-1],
    )
    pr.writeMSA(str(training_dir / "training_sequences.fasta"), pr.MSA(result[0]))
    replica.simulation_QC(result, dump_dir=str(training_dir))

# Use the existing OPPI wrapper to draw the requested number of candidates
# from each saved replica and write the per-chain score table.
oppi.Multi_replica_sample(
    kronecker_matrix=features,
    where=str(root),
    reduced=reduced,
    generic_mutant_file_name="samples.fasta",
    bdm_sampling=5000,  # candidates requested per replica
    bdm_sample=True,
    type_="generated",
)

# Average parameters across saved replicas, then sample this many sequences
# for each saved replica probability matrix.
ensemble_msa, ensemble_scores = oppi.Ensemble_sample(
    where=str(root),
    reduced=reduced,
    generic_mutant_file_name="ensemble_samples.fasta",
    kronecker_matrix=features,
    bdm_sampling=5000,  # candidates requested per replica probability matrix
)
```

Here, `bdm_sampling=5000` requests 5000 BDM-generated sequences per replica; in the ensemble call it requests 5000 for each saved replica probability matrix. These are illustrative counts—choose counts and replica numbers appropriate to the system and available compute. `Multi_replica_sample()` writes scores to `per_chain_sampled_seq_log_likelihood.csv` in the replica root. `Ensemble_sample()` writes its FASTA and score table under `final_sampling_AVRG_PARAM_unique_proba_mat/`. `calc_energy_multireplica()` can score existing per-chain FASTAs stored under each chain's `final_sampling/` directory. The notebook contains the project's IL2/IL2RB examples and additional analysis.

`make_af3_json_multireplica()` prepares JSON inputs but does not run AlphaFold 3. It is currently tailored to the IL/ILRB example: it splits the concatenated sequence at residue 133 and uses chain IDs `IL` and `ILRB`. Adapt it for other complexes. Its `confidence_threshold` is a score quantile, not an AF3 confidence value.

## Reproducibility and citation

Keep the input alignment, reference and position indices, sampling settings, random baseline, and software/GPU environment with each run. See the [preprint](https://www.biorxiv.org/content/10.64898/2026.03.10.710391v1.full). No `LICENSE` file is currently included; check with the maintainers before reusing or redistributing the code.
