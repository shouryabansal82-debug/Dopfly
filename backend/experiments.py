from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import replace
from .lif_engine import LIFConfig, run_lif

def scenario_summary(result,label):
    return {"Scenario":label,"Mean firing rate (Hz)":result["mean_rate"],
      "Active neuron fraction":result["active_fraction"],
      "Spiking neurons":int(np.sum(result["rates"]>0)),"Total spikes":result["total_spikes"]}

def run_paired_experiment(fast_matrix,da_matrix,config:LIFConfig,perturbed_multiplier:float):
    baseline_cfg=replace(config,dopamine_multiplier=1.0)
    perturbed_cfg=replace(config,dopamine_multiplier=float(perturbed_multiplier))
    return run_lif(fast_matrix,da_matrix,baseline_cfg),run_lif(fast_matrix,da_matrix,perturbed_cfg)

def experiment_metrics(baseline,perturbed,node_ids):
    delta=perturbed["rates"]-baseline["rates"]
    nodes=pd.DataFrame({"node_id":node_ids,"baseline_rate_hz":baseline["rates"],
      "perturbed_rate_hz":perturbed["rates"],"delta_rate_hz":delta,
      "absolute_delta_rate_hz":np.abs(delta)}).sort_values("absolute_delta_rate_hz",ascending=False)
    metrics=pd.DataFrame([scenario_summary(baseline,"Baseline (DA multiplier 1.0)"),
      scenario_summary(perturbed,f"Perturbed (DA multiplier {perturbed['config']['dopamine_multiplier']:.2f})")])
    return metrics,nodes
