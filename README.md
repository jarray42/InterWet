# MD_Wetting — Python prediction and validation tools

A Python implementation of the post-processing and screening methodology in:

A. Jarray, H. Wijshoff, J. A. Luiken and W. K. den Otter, **Systematic approach for wettability prediction using molecular dynamics simulations**, *Soft Matter* **16**, 4299–4310 (2020). [DOI: 10.1039/D0SM00197J](https://doi.org/10.1039/D0SM00197J).

This addition complements the existing `Water/` and `Acetone/` LAMMPS examples. It implements the downstream calculations that were previously carried out manually using spreadsheets and MATLAB. It does not replace the force-field parameterisation or claim to reproduce the molecular simulations independently.

## Installation and quick start

Python 3.10+; NumPy and Matplotlib. LAMMPS and EMC are required only for generating new molecular-simulation data; they are not needed for screening the included compounds.

```bash
python -m pip install -r requirements.txt
python MD_Wetting.py list
python MD_Wetting.py predict Acetone PTFE
python MD_Wetting.py predict Water PMMA
python MD_Wetting.py sphere PTFE --beta 0.6255 --output PTFE_spheres.png --show
python MD_Wetting.py screen PMMA --output PMMA_screen.csv
python MD_Wetting.py validate --output validation_results
python -m unittest discover -s tests -v
```

The `--show` option opens the rotatable Matplotlib 3D figure in an interactive desktop backend. Omit it for servers or batch processing. The screenshot in `validation_results/PTFE_spheres.png` is generated from the supplied data; it is not copied from the article.

## Workflow

1. Prepare an equilibrated molecular system using EMC, MAPS or another appropriate builder and an explicitly justified force field. Use the existing LAMMPS examples as historical inputs, not as validated current templates.
2. Obtain time-resolved **signed intermolecular** dispersion, electrostatic and hydrogen-bond energies, with a consistent treatment of long-range electrostatics. For the article's NVT protocol, use the final 20 ps of a 200 ps run with a 1 fs timestep.
3. Calculate Hansen solubility components using Eq. (4), and compute the total with Eq. (3). Supply accessible volume and surface area from the published table, an external geometry calculator, or the optional numerical XYZ routine described below.
4. Calculate surface tension (liquids) or surface free energy (solids) using Eq. (7), contact angles using Eq. (10), and screen liquids using the 3D wettability space. Equations (5), (6), and (9) are also implemented for inputs with a physical molar volume.

### From LAMMPS output to HSP

For independently verified signed intermolecular energy data, provide a CSV with the header:

```csv
step,E_disp_kcal_mol,E_polar_kcal_mol,E_hbond_kcal_mol,volume_A3
```

Energy values are LAMMPS `real` units (kcal/mol of simulation boxes), volume is the entire simulation cell in angstrom cubed, and steps must be uniformly spaced. The sample file `examples/synthetic_energies.csv` is synthetic, intended only to exercise the parser and the unit conversion. No real trajectory or raw energy history was supplied.

```bash
python MD_Wetting.py hsp examples/synthetic_energies.csv
python MD_Wetting.py hsp path/to/sol3.txt --format sol3 --window-ps 20 --legacy-mode rms
```

The signed-energy mode applies Eq. (4): take the square root of the negative mean intermolecular energy divided by the fixed NVT volume, then convert to MPa^0.5. It rejects positive mean energy components instead of masking them with an absolute value. It rejects insufficient trajectory duration or irregular steps. It reports frame count and selected steps. It does not estimate an independent-sample uncertainty from correlated frames.

The existing `sol3.txt` files contain step, total, dispersion, polar and hydrogen-bonding HSP magnitudes. RMS averaging of the three components is equivalent to Eq. (4) only if they were calculated from nonpositive intermolecular energies at constant volume. `--legacy-mode arithmetic` reproduces the tutorial's direct averaging convention. Neither mode can recover missing signs, missing reciprocal-space energy or a faulty force field. The tutorial uses 20 ps example runs and a shorter averaging window; override the default 20 ps explicitly for such demonstrations. This is not equivalent to the paper's production protocol.

### Sixth-power mixing calculator

```bash
python MD_Wetting.py mix data/water_pair_coeffs.csv
python MD_Wetting.py mix /path/to/EMC/water.data
python MD_Wetting.py mix data/water_pair_coeffs.csv > pair_coeffs.in
```

The CSV columns are `atom_type,epsilon,sigma` (kcal/mol, Å). The `.data` reader extracts only diagonal two-parameter `Pair Coeffs` sections. The program generates all unique pairs using the sixth-power mixing rule, matching the Class_mix_calculator workbook. `--rule arithmetic` uses geometric epsilon/arithmetic sigma; `--rule geometric` uses geometric epsilon and sigma. Explicitly choose a rule and `--style` appropriate to the force field. Generating commands does not modify the source data file or automatically infer donor/acceptor assignments.

### Molecular geometry (optional approximation)

```bash
python MD_Wetting.py geometry examples/water.xyz --probe 1.4 --points 8192
python MD_Wetting.py geometry examples/water.xyz --probe mean-heavy --points 32768
```

Supply a standard XYZ file for a **single, unwrapped molecule** (or polymer oligomer). Optionally append a van der Waals radius in Å to each atom line: `O x y z 1.4`. The algorithm integrates the exposed portions of the union of probe-expanded atomic spheres using Fibonacci quadrature; volume is computed through the divergence theorem. It is an approximate solvent-accessible geometry calculator, not a byte-for-byte reconstruction of MAPS/Richmond. Use the same probe/radius convention for solids and liquids; test convergence against a larger point count. `mean-heavy` averages non-hydrogen atom radii as an explicit approximation inspired by the spreadsheet's heavy-atom counts. The article does not specify every radius; defaults for H, S and Cl are conventional assumptions, and supplied per-atom radii override defaults. The article's listed C, N, O, Si, F and Br radii are implemented. The original VMD input uses another radius convention; those values are not silently substituted. For exact numerical reproduction of the published work, use its tabulated geometry values, not the optional estimator. The example XYZ coordinates are the first three atoms of the supplied water data file, not a newly equilibrated conformation.

### New materials

Create a CSV following `examples/custom_materials.csv`, with columns `name,delta_d,delta_p,delta_h,volume_A3,area_A2,molar_volume_cm3_mol`. The last column is optional for Eqs. (7) and (10), but mandatory for Eqs. (5), (6) and (9). Use the same molecular size/oligomer convention as the article. The accessible volume is not the molar volume and neither is the simulation box volume.

```bash
python MD_Wetting.py predict Acetone PTFE --data examples/custom_materials.csv
python MD_Wetting.py predict Acetone PTFE --data examples/custom_materials.csv --surface-equation 6 --angle-equation 9 --beta 0.632
```

The example contains Acetone and PTFE with data from the published table, with molar volumes from the surface workbook (the polymer's molar-volume convention should be verified before interpreting Eq. 9). Equation (10) is the default and does not require molar volume. Use `--total-only` only to explore the alternative approximation discussed in the paper for predominantly dispersive PP and PS substrates; it is not the default and does not use three-component weighting.

## Scientific equations and units

- Eq. (3): delta = sqrt(delta_d^2 + delta_p^2 + delta_h^2).
- Eq. (4): delta_k = sqrt(-mean(E_inter,k)/V_box). The exact SI conversion from kcal/mol/Å^3 to MPa is 4184/(N_A * 10^-30 * 10^6).
- Eqs. (5–6): gamma = k Vm^(1/3) times the unweighted or weighted sum of squared HSPs; k = 0.0171. Vm is in cm³/mol and HSPs in MPa^0.5.
- Eq. (7): gamma = 0.1 alpha (Va/Sa) [delta_d^2 + b(delta_p^2 + delta_h^2)] in mN/m; the factor 0.1 converts MPa·Å to mN/m. Default alpha = 0.504 and b = 0.6225, as fitted in the paper. The workbook uses alpha = 0.5041. Beerbower's Eq. (6) uses b = 0.632 (pass `--beta 0.632` for Eq. 6). No coefficients are refitted.
- Eq. (9): cos(theta) = -1 + 2 (Vm_s/Vm_l)^(1/6) times the weighted HSP inner product divided by the liquid's weighted squared norm.
- Eq. (10): replace the molar-volume factor with sqrt[(Va_s/Sa_s)/(Va_l/Sa_l)]. The raw cosine is preserved; values >=1 indicate complete wetting and are reported as 0 degrees, avoiding Excel ACOS domain errors. A raw cosine <=-1 is reported as the nonwetting limit. This saturation rule is a numerical/physical boundary convention, not a new fit.
- Wetting coordinates q = sqrt(Va/Sa)*(delta_d,sqrt(b)*delta_p,sqrt(b)*delta_h), in sqrt(MPa·Å). The sphere for a target theta has center q_s/(1+cos(theta)) and radius ||center||. A liquid is inside the sphere precisely when its predicted contact angle does not exceed theta, except at the undefined zero-HSP origin. The plotted thresholds 15 and 90 degrees follow Fig. 9. The text uses b=0.6225 for angle prediction and b=0.6255 in the sphere section; `--beta` makes this difference explicit. Default b is consistently 0.6225 unless overridden. The plot displays the positive octant and equal physical scaling of axes. Surfactant points represent the model's static predictions, not dynamic adsorption effects.

## Validation and provenance

`data/paper_table1.csv` transcribes all 74 published Table 1 rows (rounded values), including missing experimental data and printed inconsistencies. Experimental ranges are averaged for comparison, as described in the article. The default `data/screening_materials.csv` differs in **one documented input**: Trisilane accessible area is 367.48 Å² from the supplied workbook cell Z40 rather than 67.5 Å² in the printed table. All original table values are preserved in `paper_table1.csv`; use `--data data/paper_table1.csv` to reproduce them literally. Additional discrepancies remain flagged in `source_note`. No experimental values or fit coefficients are changed to improve agreement.

The source workbooks were used to extract cached numeric inputs and validation targets (not to infer new experimental results):

- `workbook_surface.csv`: 73 usable material rows with complete HSP/geometry data and cached Eq. 7 results, from sheet `Surface tension and data` (columns C:E, Y:Z, AB). This includes materials and versions of values that differ from the final publication, such as ethylene glycol and POM.
- `workbook_contact_materials.csv` and `workbook_contact_experiments.csv`: the original contact worksheet inputs and 64 numerical experimental observations from eight polymers. Note that P/Q are area/volume respectively despite the headings in row 24. Some spreadsheet angle formulas use total HSP or differing b values; the program calculates a single consistent Eq. (10) and does not force agreement with those alternative formulas. The workbook's `O=(Q/P)^3` is a geometry surrogate, not a physical molar volume.
- `workbook_mixing_checks.csv`: 169 cached pair-coefficient calculations across the seven worksheets of Class_mix_calculator.xlsx.

Run `validate` to regenerate the parity plots, detailed tables, and JSON summary. Cached surface tensions are reproduced within 1.5e-14 mN/m using the workbook alpha. All mixing values agree within floating-point precision. For the 64 supplied contact-angle observations, consistent Eq. (10) with b=0.6255 and workbook material inputs gives MAE about 5.15 degrees and RMSE about 7.83 degrees. These are recalculations against supplied datasets, not new independent experimental validation. Reported aggregate deviations in the article are not assumed to be the same statistic as MAE/RMSE.

The raw Table 1 comparison flags Diethylene glycol, Trisilane, PS, Paraffin oil and Pentane for discrepancies exceeding 0.6 mN/m in gamma or 0.3 MPa^0.5 in total HSP. The flags identify items to verify, not proof of errors in the research. In particular, the PS geometry differs between Table 1 and the contact workbook, and some total HSP values are not the norm of the printed components. The all-row metric and separately labelled unflagged-row metric are both retained, and the surface parity plot shows only unflagged rows. The test suite checks equations, spreadsheet agreement, synthetic energy processing, geometry limits and the sphere identity. It does not validate MD force fields.

## Important legacy simulation issues before a full numerical release

The existing LAMMPS inputs and uploaded `TXL_run.in` have **not** been overwritten. They should be checked and executed with a documented LAMMPS version before being described as verified production inputs.

- The original water `.data` has diagonal Pair Coeffs (H: 0.013, 1.098; O: 0.274, 3.608). The supplied `water(1).data` removes this section for hybrid pair coefficients. The current input's cross coefficient 0.002249061, 2.851650799 corresponds instead to the different oxygen self parameters 0.0598, 3.2 in worksheet `2` of the mixing workbook. With the self parameters actually in the water data, sixth-power mixing gives 0.00336154972409, 3.21478799199. Verify whether explicit unlike-pair parameters were intentionally calibrated; do not silently replace them.
- Water hydrogen type is 1 in the data (O is 2); check the `hbond/dreiding/lj` coefficient syntax against the intended donor/acceptor and H atom. The acetone example also changes its H-bond parameter between dynamics and rerun. Do not select a new parameter without checking the intended force field.
- The legacy rerun excludes intramolecular neighbours while retaining Ewald, and its pair `ecoul` does not include reciprocal-space energy. A consistent intermolecular energy decomposition needs a separately verified implementation. The signed-energy reader is deliberately not a replacement for that physics.
- The water demonstration runs 20,000 steps (20 ps), compared with 200,000 steps (200 ps) in the article. PCFF/class-II and CHARMM examples are documented in the tutorial; they are not identical to the exact DREIDING/12-6 protocol in Section 2.2. Do not claim that they reproduce the article's parameterisation without validation.
- The current `pcff.frc` and templates originate from a third-party force field; redistribution terms must be checked before publishing them. They are intentionally not bundled with these additions.

## Limitations

The semi-empirical approach assumes smooth, chemically homogeneous surfaces and equilibrium contact angles; it does not calculate advancing/receding hysteresis or explicitly simulate a droplet. Predictions for strongly polar liquids on dispersive polymers such as PS and PP can be biased. Neither liquid mixtures nor dynamic surfactant adsorption are modelled by a simple linear mixing assumption; obtain their actual HSPs from an appropriate calculation. Refer to Section 3 and the conclusions of the paper for the model limitations.

## Citation and licence

Cite the 2020 article above. The existing MD_Wetting repository has a CC0 licence. Retain the repository's licence for the new code subject to the maintainer's approval; the published table is attributed to the article (CC BY 3.0). Spreadsheet-derived material was supplied by the maintainer for this draft; verify its public redistribution rights before publishing. No full proprietary force-field files or original workbooks are included. `CITATION.cff` points to the scientific article; no software DOI or release version is invented.

## Original LAMMPS tutorial and additional citation

Scripts for computing the solubility parameter, surface tension, and wetting properties of liquids

To cite, please use: Jarray A.,  Wijshoff  H.,  Jurriaan  L.  A.,  and  den  Otter  W.  K.,  Systematic  approach  for wettability prediction using molecular dynamics simulations,Soft Matter16, 4299-4310 (2020)

and/or

Jarray A., Feichtinger A., and Scholten E,  Linking intermolecular interactions and rheological behaviour in capillary suspensions. Journal of Colloid and Interface Science 627, 415-426 (2022).

 
 
 To launch, you need to install lammps, and run using the compute_SP file using the command: 
 
 lmp_serial <compute_SP.in  (for parallel run, use mpirun -np 4 lmp_mpi -in compute_SP.in)

For more help,  tutorial: [Basic_Tutorial.docx](https://github.com/user-attachments/files/17265651/Basic_Tutorial.docx)
