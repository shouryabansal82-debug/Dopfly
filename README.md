# DopaFly — Connectome-Driven Experimental Workbench

DopaFly is an interactive Streamlit research prototype for exploring connectome-constrained neural dynamics and DA-labelled pathway sensitivity in Drosophila.

## Launch the Streamlit workbench

Deploy from this repository using [Streamlit Community Cloud](https://share.streamlit.io/):

1. Sign in to Streamlit Community Cloud with GitHub.
2. Select this repository: `shouryabansal82-debug/Dopfly`.
3. Select branch `main`.
4. Set the main file path to `app.py`.
5. Deploy, then upload your connectome edge CSV in the sidebar.

The app provides:
- Connectome CSV upload and sparse directed network construction.
- DA-labelled source-node and downstream-target explorer.
- Selection of nodes for time-windowed input-current perturbation.
- A clinical-research-inspired study workflow with reference, reduced, blocked and increased model-contribution scenarios for one selected DA-labelled source pathway.
- Matched reference and pathway-perturbed LIF comparisons, with other DA-labelled source rows held at reference contribution.
- Direct-target response plots, node-level response rankings, voltage traces, response tables and reproducibility manifests.
- DA-parameter sweeps with response curves.

## Google Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shouryabansal82-debug/Dopfly/blob/main/notebooks/DopaFly_Colab.ipynb)

The Colab notebook clones the repository, imports the modular backend, asks you to upload the edge CSV, runs a baseline and matched DA-parameter comparison, and exports result files. The Streamlit app and Colab notebook now import the same modular backend. The Streamlit interface adds interactive node-selection and time-windowed stimulation controls; the Colab notebook provides a reproducible notebook workflow. Validate both interfaces with the same uploaded dataset and settings before reporting numerical results.

## Local execution

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Input data

Upload a CSV containing source and target identifiers. Supported aliases include `source/from/pre_root_id` and `target/to/post_root_id`. Optional fields include synapse weight, neuropil and transmitter annotation. The app does not bundle a dataset.

## Model assumptions and limitations

- Directed matrix convention: `W[i,j]` represents an edge from presynaptic node `i` to postsynaptic node `j`.
- GABA-labelled fast edges receive a negative sign; other fast edges are positive in this simplified model.
- DA-labelled edges are represented separately as a modulatory current term.
- The DA multiplier is dimensionless. It is not dopamine concentration, receptor occupancy, medication dose or a pharmacological intervention.
- The LIF model is exploratory and is not calibrated as a validated Drosophila physiological model.
- The receptor guide does not infer cell-specific Dop1R1, Dop1R2, Dop2R or DopEcR expression or intracellular signalling.
- Simulated firing rates are not observed locomotion, sleep, learning, disease severity or clinical outcomes.

DopaFly is not a validated Parkinson's disease model, clinical tool, drug-response predictor or replacement for animal experiments. Its 3Rs motivation is computational hypothesis prioritisation; do not claim confirmed animals saved without independent laboratory records. Confirm dataset release, provenance, licensing and annotation semantics before research dissemination.


## Circuit Studio and the 3Rs

The researcher-facing **Circuit Studio** creates an editable experimental overlay on the uploaded connectome. Researchers can:
- Inspect an observed edge and its source, target, transmitter annotation and neuropil.
- Change its weight in the experimental copy or exclude it from that model run.
- Add explicitly labelled hypothetical connections between existing nodes.
- Reset the overlay to the uploaded connectome.
- Run the existing LIF experiment and parameter sweep using the edited network matrices.

**Data integrity:** the uploaded CSV and observed edge table are not rewritten. Edits are in-memory experimental assumptions, not new biological observations. Hypothetical edges are marked separately from observed-upload edges.

**Ethical purpose:** DopaFly is designed as a dry-lab hypothesis-prioritisation and training environment aligned with the 3Rs—Replacement, Reduction and Refinement. It may help researchers screen computational hypotheses, identify informative conditions and better target follow-up work, potentially reducing unnecessary animal use. It has not been validated to replace all preclinical animal studies or establish that animal use has been avoided. Any claim of replacement or reduction requires independent validation, institutional ethical review and documented evidence.

The current model remains a simplified exploratory LIF network. It does not model receptor-specific dopamine signalling, disease progression, pharmacokinetics, whole-organism physiology or clinical outcomes. A visualised pathway edit is a model assumption, not an intervention performed in a fly or patient.


## Pathway perturbation study interface

The Experiment Bench now allows a researcher to select a DA-labelled source node and compare:
- **Reference:** selected source's DA-labelled outgoing matrix contribution remains unchanged.
- **Reduced:** the selected source's DA-labelled matrix row is scaled down.
- **Blocked:** the selected source's DA-labelled matrix row is set to zero for the model run.
- **Increased:** the selected source's DA-labelled matrix row is scaled up.

The perturbation is applied to that source neuron's outgoing DA-labelled row only; other DA-labelled source rows remain at reference contribution. The interface reports direct-target simulated firing-rate changes alongside network-level summaries.

**Important:** these are mathematical sensitivity scenarios. The increased condition does not simulate dopamine release, and the blocked condition does not simulate a drug or receptor antagonist. The model has no dopamine concentration, release/reuptake kinetics, receptor occupancy, cell-specific receptor signalling, pharmacokinetics or validated clinical interpretation. Use the outputs only for exploratory hypothesis prioritisation.
