from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import scipy.sparse as sp

@dataclass
class LIFConfig:
    duration_ms: float=300.0
    dt_ms: float=1.0
    external_current: float=18.0
    noise_std: float=0.15
    synaptic_gain: float=0.015
    dopamine_multiplier: float=0.7
    dopamine_gain: float=1.0
    dopamine_sign: float=1.0
    tau_m_ms: float=20.0
    tau_syn_ms: float=5.0
    threshold_mv: float=-50.0
    reset_mv: float=-65.0
    leak_mv: float=-65.0
    refractory_ms: float=2.0
    seed: int=7
    plasticity: bool=False
    learning_rate: float=0.0005
    weight_min: float=0.0
    weight_max: float=5.0

    def validate(self):
        if self.duration_ms<=0 or self.dt_ms<=0 or self.dt_ms>self.tau_m_ms:
            raise ValueError("Duration and dt must be positive; dt should be smaller than tau_m.")
        if self.tau_m_ms<=0 or self.tau_syn_ms<=0: raise ValueError("Time constants must be positive.")
        if self.noise_std<0 or self.synaptic_gain<0: raise ValueError("Noise and gain cannot be negative.")
        if self.weight_min>self.weight_max: raise ValueError("weight_min cannot exceed weight_max.")

def run_lif(fast_matrix, da_matrix, config: LIFConfig, stimulus_indices=None, stimulus_amplitude=0.0, stimulus_start_ms=0.0, stimulus_end_ms=None):
    config.validate()
    rng=np.random.default_rng(config.seed); n=fast_matrix.shape[0]
    steps=max(1,int(round(config.duration_ms/config.dt_ms))); dt=config.dt_ms
    fast=fast_matrix.copy().tocsr(); da=da_matrix.copy().tocsr()
    if da.nnz: da.data*=float(config.dopamine_multiplier)
    voltage=np.full(n,config.leak_mv,dtype=np.float32)
    refractory=np.zeros(n,dtype=np.int32); fast_trace=np.zeros(n,dtype=np.float32); da_trace=np.zeros(n,dtype=np.float32)
    spikes=np.zeros((steps,n),dtype=np.uint8); voltage_hist=np.zeros((steps,n),dtype=np.float32)
    fast_alpha=np.exp(-dt/config.tau_syn_ms); da_alpha=np.exp(-dt/(config.tau_syn_ms*3.0))
    alpha_m=dt/config.tau_m_ms; refractory_steps=max(1,int(round(config.refractory_ms/dt)))
    pre_trace=np.zeros(n,dtype=np.float32); post_trace=np.zeros(n,dtype=np.float32)
    pre_decay=np.exp(-dt/20.0); post_decay=np.exp(-dt/20.0)
    plastic_fast=fast.copy(); plastic_da=da.copy()
    fcoo=plastic_fast.tocoo(); dcoo=plastic_da.tocoo()
    fr,fc,fv=fcoo.row,fcoo.col,fcoo.data.copy()
    dr,dc,dv=dcoo.row,dcoo.col,dcoo.data.copy()
    plasticity_trace=[]
    stimulus_mask=np.zeros(n,dtype=bool)
    if stimulus_indices is not None:
        valid_idx=np.asarray(list(stimulus_indices),dtype=int)
        valid_idx=valid_idx[(valid_idx>=0)&(valid_idx<n)]
        stimulus_mask[valid_idx]=True
    stim_start=max(0,int(round(float(stimulus_start_ms)/dt)))
    stim_end=steps if stimulus_end_ms is None else min(steps,int(round(float(stimulus_end_ms)/dt)))
    for t in range(steps):
        fast_trace*=fast_alpha; da_trace*=da_alpha
        fast_current=np.asarray(plastic_fast.T@fast_trace).ravel()
        da_current=np.asarray(plastic_da.T@da_trace).ravel()
        noise=rng.normal(0.0,config.noise_std,n) if config.noise_std else 0.0
        active=refractory<=0
        stimulus=np.zeros(n,dtype=np.float32)
        if stim_start<=t<stim_end and np.any(stimulus_mask):
            stimulus[stimulus_mask]=float(stimulus_amplitude)
        total=(config.external_current+stimulus+config.synaptic_gain*fast_current+
          config.synaptic_gain*config.dopamine_gain*config.dopamine_sign*da_current+noise)
        voltage[active]+= (-(voltage[active]-config.leak_mv)+total[active])*alpha_m
        refractory[refractory>0]-=1
        fired=(voltage>=config.threshold_mv)&active
        spikes[t,fired]=1; voltage[fired]=config.reset_mv; refractory[fired]=refractory_steps
        fast_trace[fired]+=1.0; da_trace[fired]+=1.0; voltage_hist[t]=voltage
        if config.plasticity and np.any(fired):
            pre_trace*=pre_decay; post_trace*=post_decay
            if fr.size:
                delta=config.learning_rate*(pre_trace[fr]*fired[fc].astype(np.float32)-post_trace[fc]*fired[fr].astype(np.float32))
                signs=np.sign(fv)
                magnitudes=np.clip(np.abs(fv)+delta,config.weight_min,config.weight_max)
                fv=signs*magnitudes
            if dr.size:
                delta_da=config.learning_rate*(pre_trace[dr]*fired[dc].astype(np.float32)-post_trace[dc]*fired[dr].astype(np.float32))
                dv=np.clip(dv+config.dopamine_gain*config.dopamine_multiplier*delta_da,config.weight_min,config.weight_max)
            pre_trace[fired]+=1.0; post_trace[fired]+=1.0
            plasticity_trace.append({"step":t,"mean_fast_weight":float(np.mean(fv)) if fv.size else 0.0,
              "mean_da_weight":float(np.mean(dv)) if dv.size else 0.0})
            if fr.size: plastic_fast=sp.coo_matrix((fv,(fr,fc)),shape=(n,n)).tocsr()
            if dr.size: plastic_da=sp.coo_matrix((dv,(dr,dc)),shape=(n,n)).tocsr()
    rates=spikes.sum(axis=0)/(steps*dt/1000.0)
    return {"spikes":spikes,"voltage":voltage_hist,"rates":rates,"mean_rate":float(np.mean(rates)),
      "active_fraction":float(np.mean(rates>0)),"total_spikes":int(spikes.sum()),
      "fast_weights_initial":fast_matrix.copy(),"da_weights_initial":da_matrix.copy(),
      "fast_weights_final":plastic_fast,"da_weights_final":plastic_da,
      "plasticity_trace":plasticity_trace,"config":asdict(config)}
