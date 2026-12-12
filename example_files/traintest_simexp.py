import os
import sys

CODE_ROOT      = "../DNA_digitwin"
MC_DFM_ROOT    = "../MC-DFM"
FORMFACTOR     = os.path.join(CODE_ROOT, "formfactors", "AuNP-fitted.txt")

sys.path.append(CODE_ROOT)
sys.path.append(MC_DFM_ROOT)

from datasets import ExperimentalParams, SimulationParams, Dataset
import bo

OUT_ROOT = "./Optimization_simexp"

CANDIDATES = [
    # (C_NaCl [mM], experimental I(q) file)
    (24.0, "../experiments/260506_npys/merged_24mM.npy"),
    (30.0, "../experiments/260506_npys/merged_30mM.npy"),
    (35.0, "../experiments/260506_npys/merged_35mM.npy"),
]

datasets = []
for idx, (C_NaCl, exp_path) in enumerate(CANDIDATES):
    ds = Dataset(
        id       = f"d{idx}",
        exp_path = exp_path,
        exp      = ExperimentalParams(C_NaCl=C_NaCl),
        sim      = SimulationParams(),       # filled by mappings during BO
        out_dir  = os.path.join(OUT_ROOT, f"d{idx}"),
        datatype = "iq",                     # set "iq" if files are I(q)
    )
    datasets.append(ds)

# We are optimizing for the two mapped parameters; zeta potential and debye length
FIXED = {
    "A":   90.0,  "phi":  0.01
}

param_cfg = {
    "global": {
        "w1": {"bounds": (0.1, 10.0),  "init": 1.0}, # True value 1.0
        "w2": {"bounds": (0.0, 5E-8), "init": 0.0},
        "w3": {"bounds": (-0.007, -0.0001), "init": -0.001}, # True value -0.0015
        "w4": {"bounds": (0.0, 0.15), "init": 0.1},

        **{name: {"bounds": (v, v), "init": v, "fixed": v}
        for name, v in FIXED.items()},
    },
    "local": {},
}
ps = bo.ParamSpace(param_cfg, dataset_ids=[d.id for d in datasets])

print(bo.describe_training_config(ps, mode="map"))

PARALLEL_CFG = {
    "partition":     "gpu-a40",
    "account":       "zeelab",
    "gpus":          1,
    "mem":           "40G",
    "time":          "10:00:00",
    "module_loads":  ["ssmc/miniconda/3.9", "cuda/11.8.0"],
    "venv_activate": "/gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate",
    "code_root":     CODE_ROOT,
    "mc_dfm_root":   MC_DFM_ROOT,
    "poll_interval": 15.0,
    "max_wait":      4 * 3600,
}

os.makedirs(OUT_ROOT, exist_ok=True)
objective = bo.make_global_objective(
    datasets          = datasets,
    ps                = ps,
    ffpath            = FORMFACTOR,
    out_root          = OUT_ROOT,
    trim_tail         = 0,
    sim_defaults      = {"steps": 15_000_000, "N": 5000,
                        "device": "gpu", "plot": False,
                        'poly': 0.1, 'Ntypes': 8},
    mode              = "map",
    scattering_method = "mcdfm", # scattering_kwargs = {"N_grid": 300}, only for saxsfft
    metric            = "apdist",
    compare_q_range   = (0.003, 0.025),
    parallel          = True,
    parallel_cfg      = PARALLEL_CFG,
)

best_x_phys, history = bo.run_bo(
    objective_fn = objective,
    ps           = ps,
    ffpath       = FORMFACTOR,
    n_iters      = 20,
    seed         = 42,
)

best = ps.decode(best_x_phys)["global"]
print(f"Optimized w1 = {best['w1']:.4f}")
print(f"Optimized w2 = {best['w2']:.4f}")
print(f"Optimized w3 = {best['w3']:.4f}")
print(f"Optimized w4 = {best['w4']:.4f}")
print(f"Best loss   = {history[-1]:.6f}")
