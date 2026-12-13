# DopaFly — Connectome-Constrained Neural-Dynamics Workbench

DopaFly contains the original interactive Streamlit workbench plus a modular Python backend and a Google Colab workflow.

## Open the Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shouryabansal82-debug/Dopfly/blob/main/notebooks/DopaFly_Colab.ipynb)

1. Open the notebook using the badge.
2. Run the cells from top to bottom.
3. Upload your connectome edge CSV when prompted.
4. Inspect the baseline LIF run and matched DA-parameter sensitivity comparison.
5. Download scenario metrics, node-level responses and the run manifest.

The Colab notebook imports the modular code in `backend/`. The current Streamlit app retains its original self-contained implementation; the notebook and app should be treated as separate execution interfaces until their model implementations are formally reconciled and tested.

## Repository layout

```text
Dopfly/
├── app.py
├── backend/
│   ├── __init__.py
│   ├── connectome.py
│   ├── lif_engine.py
│   └── experiments.py
├── notebooks/
│   └── DopaFly_Colab.ipynb
├── DopaFly_Complete_Connectome_LIF_Plasticity.ipynb
└── requirements.txt
```

## Run the Streamlit app locally

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Upload your edge CSV in the app sidebar. No dataset is bundled by default.

## Input data

Accepted source columns include `source`, `from`, `pre_root_id`; target columns include `target`, `to`, `post_root_id`. Optional fields include synapse weight, neuropil and transmitter annotations.

## Scientific scope and interpretation

- Directed matrix convention: `W[i,j]` represents an edge from presynaptic node `i` to postsynaptic node `j`.
- GABA-labelled fast edges are assigned a negative sign; other non-DA edges are positive in this simplified prototype.
- DA-labelled edges are represented separately and enter through an explicit modulatory current term in the Colab backend.
- The DA multiplier is dimensionless. It is not dopamine concentration, receptor occupancy, medication dose or a pharmacological intervention.
- Optional STDP-inspired plasticity is a modelling scaffold, not a validated Drosophila learning rule.
- Receptor-specific expression and intracellular signalling are not inferred from the edge CSV.

**DopaFly is an exploratory computational prototype.** It is not a validated Parkinson's disease model, disease-progression predictor, clinical tool, validated behavioural model or replacement for animal experiments. Simulated firing rates must not be presented as locomotion, sleep, learning or disease severity. Do not claim confirmed animals saved without independent laboratory records.

Validate dataset release, provenance, licensing, edge semantics, model assumptions and all biological interpretations independently before research dissemination.
