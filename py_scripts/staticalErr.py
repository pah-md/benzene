# -*- coding: utf-8 -*-
"""
Final Static Error Validation Framework (Fine-Tuned)
- Generates separate AIMD conservation and 2x2 MLIP error plots.
- Outputs and saves a formatted statistical text report.
"""

import os
import sys
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from ase.io import read
from ase.calculators.mixing import SumCalculator
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
TRAJ_FILE = "../ref_aimd_2500K.traj"
#MODEL_CHOICE = "mace_off24m"
MODEL_CHOICE = "mace_finetuned"
CUSTOM_MODEL_PATH = "../fineTunedModels/finetuned_compiled.model"
AIMD_TITLE = "WB97XD3BJ/6-311G** Constant Energy AIMD"  

PLOT_AIMD = "aimd_conservation_finetuned.png"
PLOT_MLIP = "mlip_error_diagnostics_finetuned.png"
REPORT_FILE = "static_error_report_finetuned.txt"
EV_TO_KCAL = 23.060541945329334
# ==============================================================================

def get_calculator(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_name.lower() == "mace_off24m":
        # In updated environments, model="medium" defaults to MACE-OFF24(M)
        from mace.calculators import mace_off
        mace_off24_url = "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off24/MACE-OFF24_medium.model"
        return mace_off(model=mace_off24_url, device="cuda", default_dtype="float64")
    elif model_name.lower() == "mace_finetuned":
        from mace.calculators import MACECalculator
        
        # Points directly to your fine-tuned compiled model
        mace_calc = MACECalculator(model_paths=CUSTOM_MODEL_PATH, device=device, default_dtype="float64")
        
        # Instantiate TorchDFTD3Calculator with standard wB97X damping parameters
        d3_calc = TorchDFTD3Calculator(
            damping="bj",
            s6=1.0000,
            s8=0.2641,
            a1=0.0000,
            a2=5.4959,
            device=device,
            dtype=torch.float64,
        )
        
        # Combine into an additive SumCalculator
        return SumCalculator([mace_calc, d3_calc])
        
    raise ValueError(f"Unknown MODEL_CHOICE: '{model_name}'")

def main():
    if not os.path.exists(TRAJ_FILE):
        print(f"Error: Trajectory '{TRAJ_FILE}' not found.")
        sys.exit(1)

    traj = read(TRAJ_FILE, index=":")
    num_frames = len(traj)

    # 1. EXTRACT ALL QM DATA FIRST
    qm_epot = np.array([atoms.get_potential_energy() for atoms in traj])
    qm_ekin = np.array([atoms.get_kinetic_energy() for atoms in traj])
    qm_etot = qm_epot + qm_ekin
    qm_forces = [atoms.get_forces() for atoms in traj]

    # Reference AIMD conservation
    etot_drift_ev = qm_etot - qm_etot[0]
    aimd_cons_rmse_ev = np.sqrt(np.mean(np.square(etot_drift_ev)))
    aimd_cons_mae_ev = np.mean(np.abs(etot_drift_ev))
    aimd_cons_max_ev = np.max(np.abs(etot_drift_ev))
    aimd_rel_max_error = aimd_cons_max_ev / np.abs(np.mean(qm_etot))

    # 2. RUN MLIP PREDICTIONS
    calc = get_calculator(MODEL_CHOICE)
    ml_epot = []
    ml_forces = []
    for atoms in traj:
        atoms.calc = calc
        ml_epot.append(atoms.get_potential_energy())
        ml_forces.append(atoms.get_forces())

    ml_epot = np.array(ml_epot)

    # Relative Potential Energy (referenced to Frame 0)
    qm_rel_e = qm_epot - qm_epot[0]
    ml_rel_e = ml_epot - ml_epot[0]

    # Signed and Absolute Errors
    energy_errors_ev = ml_rel_e - qm_rel_e
    energy_errors_ev[0] = 0.0  # Force Frame 0 to 0.0 by definition
    abs_e_kcal = np.abs(energy_errors_ev) * EV_TO_KCAL

    # Force errors: per-frame and flattened
    f_mae_per_frame = []
    f_max_per_frame = []
    all_f_diffs = []

    for i in range(num_frames):
        diff = np.abs(ml_forces[i] - qm_forces[i])
        f_mae_per_frame.append(np.mean(diff))
        f_max_per_frame.append(np.max(diff))
        all_f_diffs.append(diff.flatten())

    all_f_diffs = np.concatenate(all_f_diffs)

    e_rmse_ev = np.sqrt(np.mean(np.square(energy_errors_ev)))
    e_mae_ev = np.mean(np.abs(energy_errors_ev))
    e_max_ev = np.max(np.abs(energy_errors_ev))

    f_rmse_ev = np.sqrt(np.mean(np.square(all_f_diffs)))
    f_mae_ev = np.mean(all_f_diffs)
    f_max_ev = np.max(all_f_diffs)

    # ==========================================================================
    # GENERATE AND SAVE CONSOLE REPORT
    # ==========================================================================
    report_text = f"""
==============================================================
       {MODEL_CHOICE.upper()} STATIC ERROR REPORT
==============================================================
Dataset   : {TRAJ_FILE} ({num_frames} frames)
Calculator: {MODEL_CHOICE.upper()}
Path      : {CUSTOM_MODEL_PATH}
--------------------------------------------------------------
{AIMD_TITLE}:
   Total Energy Drift RMSE : {aimd_cons_rmse_ev:.5f} eV ({aimd_cons_rmse_ev * EV_TO_KCAL:.3f} kcal/mol)
   Total Energy Drift MAE  : {aimd_cons_mae_ev:.5f} eV ({aimd_cons_mae_ev * EV_TO_KCAL:.3f} kcal/mol)
   Total Energy Drift MAX  : {aimd_cons_max_ev:.5f} eV ({aimd_cons_max_ev * EV_TO_KCAL:.3f} kcal/mol)
   Rel. Max Error Ratio    : {aimd_rel_max_error:.4e}
--------------------------------------------------------------
MLIP STATIC ACCURACY:
   Relative Energy RMSE    : {e_rmse_ev:.4f} eV ({e_rmse_ev * EV_TO_KCAL:.2f} kcal/mol)
   Relative Energy MAE     : {e_mae_ev:.4f} eV ({e_mae_ev * EV_TO_KCAL:.2f} kcal/mol)
   Relative Energy MAX     : {e_max_ev:.4f} eV ({e_max_ev * EV_TO_KCAL:.2f} kcal/mol)
   Force Component RMSE    : {f_rmse_ev:.4f} eV/Å
   Force Component MAE     : {f_mae_ev:.4f} eV/Å
   Force Component MAX     : {f_max_ev:.4f} eV/Å
==============================================================
"""
    print(report_text)
    
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"--> Report successfully saved to: {REPORT_FILE}")

    # ==========================================================================
    # PLOTTING SECTION 1: AIMD CONSERVATION
    # ==========================================================================
    steps = np.arange(num_frames)
    
    fig1, ax1 = plt.subplots(figsize=(8, 5), dpi=300)
    
    # Plot ONLY the Total Energy
    ax1.plot(steps, qm_etot, label="Total Energy", color="black", linestyle="-", linewidth=2.0)
    
    ax1.set_title(AIMD_TITLE, fontsize=14, fontweight="bold")
    ax1.set_xlabel("Trajectory Frame", fontsize=12)
    ax1.set_ylabel("Energy (eV)", fontsize=12)
    ax1.legend(loc="best", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.5)
    
    fig1.tight_layout()
    fig1.savefig(PLOT_AIMD)
    plt.close(fig1)

    # ==========================================================================
    # PLOTTING SECTION 2: MLIP ERROR DIAGNOSTICS
    # ==========================================================================
    fig2, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)

    color_e = "#d62728"
    axes[0, 0].plot(steps, abs_e_kcal, color=color_e, linewidth=1.5, label="|E Error|")
    axes[0, 0].set_title("Time Evolution of Energy Error", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Trajectory Frame", fontsize=11)
    axes[0, 0].set_ylabel("|E Error| (kcal/mol)", color=color_e, fontsize=11)
    axes[0, 0].tick_params(axis="y", labelcolor=color_e)
    axes[0, 0].grid(True, linestyle="--", alpha=0.4)

    axes[1, 0].hist(abs_e_kcal, bins=35, color="#1f77b4", edgecolor="black", alpha=0.75)
    axes[1, 0].axvline(e_mae_ev * EV_TO_KCAL, color="red", linestyle="--", linewidth=1.5, label=f"MAE = {e_mae_ev * EV_TO_KCAL:.3f} kcal/mol")
    axes[1, 0].axvline(e_max_ev * EV_TO_KCAL, color="purple", linestyle="-.", linewidth=1.5, label=f"MAX = {e_max_ev * EV_TO_KCAL:.3f} kcal/mol")
    axes[1, 0].set_title("Energy Absolute Error Distribution", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("|E_pred - E_ref| (kcal/mol)", fontsize=11)
    axes[1, 0].set_ylabel("Count (Frames)", fontsize=11)
    axes[1, 0].legend(frameon=True)
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[0, 1].plot(steps, f_max_per_frame, color="#9467bd", linewidth=1.5, linestyle="-", label="Force MAX")
    axes[0, 1].plot(steps, f_mae_per_frame, color="#2ca02c", linewidth=1.5, linestyle="-.", label="Force MAE")
    axes[0, 1].set_title("Time Evolution of Force Errors", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Trajectory Frame", fontsize=11)
    axes[0, 1].set_ylabel("Instantaneous Force Error (eV/Å)", fontsize=11)
    axes[0, 1].legend(loc="upper right", frameon=True)
    axes[0, 1].grid(True, linestyle="--", alpha=0.4)

    axes[1, 1].hist(all_f_diffs, bins=45, color="#ff7f0e", edgecolor="black", alpha=0.75)
    axes[1, 1].axvline(f_mae_ev, color="red", linestyle="--", linewidth=1.5, label=f"MAE = {f_mae_ev:.4f} eV/Å")
    axes[1, 1].axvline(f_max_ev, color="purple", linestyle="-.", linewidth=1.5, label=f"MAX = {f_max_ev:.4f} eV/Å")
    axes[1, 1].set_title("Force Component Absolute Error Distribution", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("|F_pred - F_ref| (eV/Å)", fontsize=11)
    axes[1, 1].set_ylabel("Count (Cartesian Components)", fontsize=11)
    axes[1, 1].legend(frameon=True)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.4)

    fig2.tight_layout()
    fig2.savefig(PLOT_MLIP)
    plt.close(fig2)

if __name__ == "__main__":
    main()


