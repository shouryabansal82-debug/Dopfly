# DopaFly — Streamlit Frontend

## Included
- `app.py` — interactive Streamlit application with a biology-first dopamine explorer, receptor guide, pathway walkthrough, what-if perturbation interface, neuron-response ranking, and literature evidence panels
- `data/connections.csv` — supplied FlyWire-compatible edge export
- `DopaFly_Complete_Connectome_LIF_Plasticity.ipynb` — original 21-section / 45-cell Colab notebook
- `requirements.txt` — Python dependencies

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Deploy on Streamlit Community Cloud
1. Upload this folder to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `app.py`.
4. Deploy.

## Dataset currently included
The supplied `connections.csv` has 710 rows, 5 columns (`From`, `To`, `Neuropil`,
`Synapses`, `Neuro Transmitter`), 264 unique source IDs, 137 unique target IDs,
and 349 unique IDs across both endpoints. It contains 9 neuropil labels and
4 transmitter labels (ACH, DA, GLUT, GABA).

This is an edge export, not a complete FlyWire connectome download. The app builds
node summaries from edge observations; it does not invent missing neuron metadata.

## Biology-first interactive features
- **Dopamine biology:** explore Dop1R1, Dop1R2, Dop2R and DopEcR in plain language.
- **Pathway walkthrough:** move from dopamine-producing neurons to release, receptor response, circuit effects and published physiological observations.
- **Biological what-if experiment:** select a motor, learning, sleep/arousal or general circuit question before running a matched network sensitivity comparison.
- **Downstream response ranking:** inspect which recorded network nodes show the largest simulated activity changes.
- **Physiology & evidence:** browse published locomotion, sleep/arousal and learning findings, kept separate from simulation outputs.

## Scientific scope
The LIF and DA-labelled-edge multiplier are exploratory computational abstractions. The receptor guide is educational literature context; receptor-specific expression and signalling are not represented in the supplied edge CSV.
They are not a validated Drosophila dopamine disease model, a pharmacological model,
or evidence of drug efficacy or altered animal behaviour. Confirm the exact FlyWire
dataset release and provenance before making research claims.
