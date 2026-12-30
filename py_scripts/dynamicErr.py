# -*- coding: utf-8 -*-
"""
MLMD Trajectory Propagation & Dynamical Validation Framework
- Propagates NVE trajectory using MACE + D3.
- Evaluates per-atom structural RMSD over time vs. ground-truth AIMD.
- Evaluates RELATIVE conservation drifts (Energy, COM Momentum, COM Angular Momentum).
- Generates publication-ready diagnostic plots and a statistical summary report.
"""

import os
import sys
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ase import units
from ase.io import read
from ase.io.trajectory import Trajectory
from ase.md.verlet import VelocityVerlet
from ase.calculators.mixing import SumCalculator
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
REF_TRAJ_FILE = "../benzene_aimd_ref.traj"
MLMD_TRAJ_FILE = "benzene_mace_d3_mlmd.traj"

# Calculator options: "mace_finetuned" or "mace_off24m"
MODEL_CHOICE = "mace_finetuned"
CUSTOM_MODEL_PATH = "../fineTunedModels/finetuned_compiled.model"

TIMESTEP_FS = 0.1  # Integration timestep matching AIMD reference (fs)
TARGET_TEMP_K = 2000.0  # Reference temperature for thermal momentum baselines

PLOT_DYNAMICS = "mlmd_relative_dynamics_drifts.png"
REPORT_FILE = "mlmd_simulation_report.txt"
# ==============================================================================


def get_calculator(model_name: str):
    """Initializes MACE combined with TorchDFTD3 dispersion corrections."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    d3_calc = TorchDFTD3Calculator(
        damping="bj",
        s6=1.0000,
        s8=0.2641,
        a1=0.0000,
        a2=5.4959,
        device=device,
        dtype=torch.float64,
    )

    if model_name.lower() == "mace_off24m":
        from mace.calculators import mace_off
        mace_off24_url = "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off24/MACE-OFF24_medium.model"
        mace_calc = mace_off(model=mace_off24_url, device=device, default_dtype="float64")
        return SumCalculator([mace_calc, d3_calc])

    elif model_name.lower() == "mace_finetuned":
        from mace.calculators import MACECalculator
        mace_calc = MACECalculator(
            model_paths=CUSTOM_MODEL_PATH,
            device=device,
            default_dtype="float64",
        )
        return SumCalculator([mace_calc, d3_calc])

    raise ValueError(f"Unknown MODEL_CHOICE: '{model_name}'")


def compute_com_angular_momentum(atoms):
    """Computes total angular momentum in the center-of-mass (COM) frame (ASE internal units)."""
    masses = atoms.get_masses()
    positions = atoms.get_positions()
    velocities = atoms.get_velocities()

    total_mass = np.sum(masses)
    r_com = np.sum(masses[:, np.newaxis] * positions, axis=0) / total_mass
    v_com = np.sum(masses[:, np.newaxis] * velocities, axis=0) / total_mass

    r_rel = positions - r_com
    v_rel = velocities - v_com

    cross_prod = np.cross(r_rel, v_rel)
    l_vec = np.sum(masses[:, np.newaxis] * cross_prod, axis=0)
    return l_vec


def main():
    if not os.path.exists(REF_TRAJ_FILE):
        print(f"Error: Reference trajectory '{REF_TRAJ_FILE}' not found.")
        sys.exit(1)

    print(f"Loading reference AIMD trajectory: {REF_TRAJ_FILE} ...")
    ref_traj = read(REF_TRAJ_FILE, index=":")
    num_frames = len(ref_traj)
    num_steps = num_frames - 1
    num_atoms = len(ref_traj[0])

    # --------------------------------------------------------------------------
    # 1 & 2. PROPAGATE MLMD TRAJECTORY
    # --------------------------------------------------------------------------
    ml_atoms = ref_traj[0].copy()
    calc = get_calculator(MODEL_CHOICE)
    ml_atoms.calc = calc

    dt = TIMESTEP_FS * units.fs
    dyn = VelocityVerlet(ml_atoms, dt)

    ml_traj_writer = Trajectory(MLMD_TRAJ_FILE, "w", ml_atoms)
    dyn.attach(ml_traj_writer.write, interval=1)

    print(f"\nStarting {MODEL_CHOICE.upper()} + D3 NVE dynamics (timestep = {TIMESTEP_FS} fs)...")
    dyn.run(num_steps)
    ml_traj_writer.close()
    print("Dynamics completed successfully.")

    # --------------------------------------------------------------------------
    # 3. EVALUATE RMSD PER ATOM OVER TIME
    # --------------------------------------------------------------------------
    print("\nReading generated MLMD trajectory for analysis...")
    ml_traj = read(MLMD_TRAJ_FILE, index=":")

    time_fs = np.arange(num_frames) * TIMESTEP_FS
    rmsd_per_atom_list = []

    for ref_frame, ml_frame in zip(ref_traj, ml_traj):
        pos_ref = ref_frame.get_positions()
        pos_ml = ml_frame.get_positions()
        
        diff = pos_ml - pos_ref
        rmsd = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        rmsd_per_atom_list.append(rmsd)

    rmsd_per_atom = np.array(rmsd_per_atom_list)

    # --------------------------------------------------------------------------
    # 4. EVALUATE RELATIVE CONSERVATION DRIFTS
    # --------------------------------------------------------------------------
    print("Evaluating relative conservation quantities...")
    etot_list = []
    p_com_mag_list = []
    l_com_mag_list = []

    for atoms in ml_traj:
        atoms.calc = calc
        epot = atoms.get_potential_energy()
        ekin = atoms.get_kinetic_energy()
        etot_list.append(epot + ekin)

        masses = atoms.get_masses()
        velocities = atoms.get_velocities()
        p_com = np.sum(masses[:, np.newaxis] * velocities, axis=0)
        p_com_mag_list.append(np.linalg.norm(p_com))

        l_com = compute_com_angular_momentum(atoms)
        l_com_mag_list.append(np.linalg.norm(l_com))

    etot = np.array(etot_list)
    p_com_mag = np.array(p_com_mag_list)
    l_com_mag = np.array(l_com_mag_list)

    # THERMAL REFERENCE BASELINES
    # 1. Total Energy Reference
    e_ref = np.abs(etot[0])
    
    # 2. Thermal Linear Momentum Reference (Assuming a pairwise collision of identical halves)
    total_mass = np.sum(ml_traj[0].get_masses())
    reduced_mass = total_mass / 4.0  # valid for a dimer of identical monomers
    p_thermal_ref = np.sqrt(reduced_mass * units.kB * TARGET_TEMP_K / 2.0)
    
    # 3. Thermal Angular Momentum Reference
    moments_of_inertia = ml_traj[0].get_moments_of_inertia()
    i_avg = np.mean(moments_of_inertia)
    l_thermal_ref = np.sqrt(i_avg * units.kB * TARGET_TEMP_K / 2.0)

    # RELATIVE DRIFTS
    # (E(t) - E(0)) / |E(0)|
    e_rel_drift = (etot - etot[0]) / e_ref
    
    # (P(t) - P(0)) / P_thermal
    p_rel_drift = (p_com_mag - p_com_mag[0]) / p_thermal_ref
    
    # (L(t) - L(0)) / L_thermal
    l_rel_drift = (l_com_mag - l_com_mag[0]) / l_thermal_ref

    e_rel_drift_max = np.max(np.abs(e_rel_drift))
    p_rel_drift_max = np.max(np.abs(p_rel_drift))
    l_rel_drift_max = np.max(np.abs(l_rel_drift))

    # --------------------------------------------------------------------------
    # REPORT GENERATION
    # --------------------------------------------------------------------------
    report_text = f"""
======================================================================
         MLMD RELATIVE DYNAMICAL ERROR & CONSERVATION REPORT
======================================================================
Reference AIMD Trajectory : {REF_TRAJ_FILE}
Calculated MLMD Trajectory: {MLMD_TRAJ_FILE}
Calculator Model          : {MODEL_CHOICE.upper()} + D3(BJ)
Total Steps Simulated     : {num_steps} (Timestep: {TIMESTEP_FS} fs)
Target Temperature        : {TARGET_TEMP_K} K
----------------------------------------------------------------------
STRUCTURAL ERROR (MLMD vs. AIMD):
   Final Frame RMSD / Atom: {rmsd_per_atom[-1]:.4f} Å
   Mean RMSD / Atom       : {np.mean(rmsd_per_atom):.4f} Å
----------------------------------------------------------------------
RELATIVE CONSERVATION DRIFTS:
   Rel. Total Energy Drift MAX : {e_rel_drift_max:.4e} (ΔE / |E_0|)
   Rel. COM Momentum Drift MAX : {p_rel_drift_max:.4e} (ΔP / P_thermal)
   Rel. Angular Mom. Drift MAX : {l_rel_drift_max:.4e} (ΔL / L_thermal)
======================================================================
"""
    print(report_text)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)

    # --------------------------------------------------------------------------
    # PLOTTING (2x2 GRID)
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)

    # Subplot 1: RMSD per atom
    axes[0, 0].plot(time_fs, rmsd_per_atom, color="#1f77b4", linewidth=2.0)
    axes[0, 0].set_title("Geometric RMSD per Atom (MLMD vs AIMD)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Simulation Time (fs)", fontsize=11)
    axes[0, 0].set_ylabel("RMSD / Atom (Å)", fontsize=11)
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    # Subplot 2: Relative Total Energy Drift
    axes[0, 1].plot(time_fs, e_rel_drift, color="#d62728", linewidth=1.5)
    axes[0, 1].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[0, 1].set_title("Relative Total Energy Drift", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Simulation Time (fs)", fontsize=11)
    axes[0, 1].set_ylabel(r"$\Delta E_\mathrm{tot}(t) \,/\, |E_\mathrm{tot}(0)|$", fontsize=11)
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    # Subplot 3: Relative COM Momentum Drift
    axes[1, 0].plot(time_fs, p_rel_drift, color="#2ca02c", linewidth=1.5)
    axes[1, 0].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[1, 0].set_title(f"COM Linear Momentum Drift ({TARGET_TEMP_K} K Baseline)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Simulation Time (fs)", fontsize=11)
    axes[1, 0].set_ylabel(r"$\Delta |\mathbf{P}_\mathrm{COM}| \,/\, P_\mathrm{thermal}$", fontsize=11)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # Subplot 4: Relative COM Angular Momentum Drift
    axes[1, 1].plot(time_fs, l_rel_drift, color="#9467bd", linewidth=1.5)
    axes[1, 1].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[1, 1].set_title(f"COM Angular Momentum Drift ({TARGET_TEMP_K} K Baseline)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Simulation Time (fs)", fontsize=11)
    axes[1, 1].set_ylabel(r"$\Delta |\mathbf{L}_\mathrm{COM}| \,/\, L_\mathrm{thermal}$", fontsize=11)
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(PLOT_DYNAMICS)
    plt.close(fig)
    print(f"Diagnostic figure successfully saved to: {PLOT_DYNAMICS}")


if __name__ == "__main__":
    main()



