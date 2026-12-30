# Fine-Tuned MACE-OFF24(m) for Pairwise Collisional Dynamics of Benzene

**Authors:** Alexander N. Morozov and Alexander M. Mebel  
**Affiliation:** Department of Chemistry and Biochemistry, Florida International University

## Overview
This repository provides a fine-tuned **MACE-OFF24(m)** machine-learned interatomic potential (MLIP) for molecular dynamics (MLMD) simulations of pairwise benzene collisions. It serves as a proof of concept toward achieving *ab initio* accuracy in large-scale simulations of polycyclic aromatic hydrocarbon (PAH) collisional dynamics and soot nucleation.

> **Full Report:** An expanded version containing complete methodological details, training protocols, error distributions, and benchmark figures is available in [`Fine-tuning the MACE-OFF foundational model.docx`](./Fine-tuning%20the%20MACE-OFF%20foundational%20model.docx).

## Method & Dataset
* **Base Model:** `MACE-OFF24(m)` [1].
* **Decoupled Dispersion Strategy:** Reference AIMD trajectories were generated at the WB97X-D3/6-311G(d,p) level (Gaussian 16 / ASE). Configurations were recalculated without dispersion WB97X/6-311G(d,p) for fine-tuning, and the analytical D3 dispersion correction is recombined at runtime.
* **Training Data (46,000 frames; 80/20 train/validation split):**
  * 1,000 frames — Benzene monomer ZPE Wigner ensemble (Newton-X)
  * 4,000 frames — Benzene monomer AIMD ($1500\text{ K}$, $2000\text{ K}$)
  * 41,000 frames — Pairwise benzene collisional AIMD ($1500\text{ K}$, $2000\text{ K}$, $2500\text{ K}$)

## Key Benchmarks
* **Validation Accuracy:** Energy RMSE of $0.2\text{ meV/atom}$ and force RMSE of $3.4\text{ meV/\AA}$ ($<0.2\%$ relative error).
* **Vibrational Modes:** Relative frequency errors suppressed below 0.40% across combustion-relevant modes; mass-weighted eigenvector relative RMSE is bound under 4%.  
* **Unseen $1500\text{ K}$ Pairwise Collision Trajectory ($2\text{ ps}$, 20,000 steps):** Energy RMSE of $13.4\text{ meV}$, force RMSE of $15.1\text{ meV/\AA}$, structural RMSD of $0.02\text{ \AA}$ per atom per 1,000 steps, and relative total energy drift $< 10^{-7}$,the center-of-mass momentum and angular momentum relative drifts  $< 10^{-13}$  .

## References
* [1] Kovács, D. P. et al. *MACE-OFF: Short-Range Transferable Machine Learning Force Fields for Organic Molecules.* J. Am. Chem. Soc. **2025**, 147, 17598–17611.
