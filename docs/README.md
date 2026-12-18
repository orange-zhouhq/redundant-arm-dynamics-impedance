# Documentation Directory (`docs/`)

This directory contains technical guides, reproducible paper figures, and PDF build scripts for the generic 7-DOF redundant manipulator dynamics identification and Cartesian impedance control repository.

## Directory Structure

```text
docs/
├── README.md                                            # This documentation index
├── redundant_arm_id_and_impedance.md                    # Technical article: 3-stage ID + Cartesian impedance & dual-arm admittance
└── identification_guide/
    ├── 7dof_dynamics_identification_guide.md            # Paper-style end-to-end dynamics identification guide (Markdown)
    ├── 7dof_dynamics_identification_guide.pdf           # Publication-grade compiled PDF version
    ├── figures/                                         # Reproducible 300 DPI benchmark figures
    │   ├── fig1_excitation_trajectories.png
    │   ├── fig2_stage3a_static_and_tilt.png
    │   ├── fig3_stage3b_eigenvalues_and_sdp.png
    │   └── fig4_bchain_stribeck_and_validation.png
    └── scripts/
        ├── generate_guide_figures.py                    # Regenerates all 4 figures from the generic 7-DOF benchmark
        └── md_to_pdf.py                                 # Compiles Markdown + figures + equations into PDF (ReportLab + Matplotlib)
```

## Regenerating Figures & PDF

```bash
# 1. Regenerate 300 DPI benchmark figures (generic 7-DOF synthetic data)
python3 docs/identification_guide/scripts/generate_guide_figures.py

# 2. Rebuild the publication-grade PDF from Markdown
python3 docs/identification_guide/scripts/md_to_pdf.py \
  --input docs/identification_guide/7dof_dynamics_identification_guide.md \
  --output docs/identification_guide/7dof_dynamics_identification_guide.pdf
```
