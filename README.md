# Redundant 7-DOF Arm Dynamics Identification & Cartesian Impedance Control

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README_ZH.md)

An open-source, hardware-agnostic reference implementation and technical guide covering **dual-chain physically consistent dynamics identification** (A-chain JTS rigid-body + B-chain motor transmission, guaranteeing `M(q) > 0`), **200 Hz base-parameter optimized excitation trajectory generation**, and **dynamically consistent Cartesian impedance & dual-arm cooperative admittance control** for 7-DOF redundant manipulators (C++17 & Python).

> **Adapting to Your Robot**: Edit the joint limits and kinematic parameters in `trajectories/config_generic_7dof.json` and pass an optional geometric collision checker callback to generate hardware-ready trajectories for any 7-DOF serial arm.

---

## Repository Overview

| Module | Files | Description |
| :--- | :--- | :--- |
| **End-to-End Identification Paper & PDF** | [docs/identification_guide/7dof_dynamics_identification_guide.md](docs/identification_guide/7dof_dynamics_identification_guide.md)<br>[docs/identification_guide/7dof_dynamics_identification_guide.pdf](docs/identification_guide/7dof_dynamics_identification_guide.pdf)<br>[docs/README.md](docs/README.md) | Publication-style end-to-end Chinese guide & compiled 9-page A4 PDF (with reproducible 300 DPI figures & build scripts) covering dual-chain modeling, base-parameter Fourier excitation design, 200 Hz–1 kHz logging & preprocessing, Stage 3A/3B & B-chain algorithms, benchmark results, and deployment troubleshooting |
| **Technical Article Draft** | [docs/redundant_arm_id_and_impedance.md](docs/redundant_arm_id_and_impedance.md) | In-depth Chinese technical article covering 3-stage excitation design, JTS vs. motor-current static calibration, physically consistent `M(q) > 0` identification, dynamically consistent null-space Cartesian impedance, and dual-arm cooperative admittance (with full references `[1]–[12]`) |
| **3-Stage & Base-Optimized Excitation** | [trajectories/generate_7dof_excitation.py](trajectories/generate_7dof_excitation.py)<br>[trajectories/generated_200Hz/](trajectories/generated_200Hz/) | Generic 7-DOF 200 Hz generator: 32-pose quintic static grid, 3-speed Stribeck sweeps, 5-harmonic Fourier excitation, plus **base-parameter QR/SVD condition-number optimization** (`--optimize-base`) with exact zero-vel/zero-acc boundary projection (`Σ k·A_k = 0, Σ k²·B_k = 0`) and multi-speed (`100%/50%`) cross-speed validation variants |
| **Dual-Chain Identification & Preprocessing** | [identification/signal_preprocessing.py](identification/signal_preprocessing.py)<br>[identification/dynamics_model.py](identification/dynamics_model.py)<br>[identification/identify_7dof.py](identification/identify_7dof.py)<br>[identification/demo_synthetic_identification.py](identification/demo_synthetic_identification.py) | Pure-NumPy zero-phase Butterworth + 4th-order central diff + multi-period synchronous averaging + stationary tare; Featherstone RNEA/CRBA + exact gravity-basis decomposition; **A-chain/B-chain decoupled identification**: Stage 3A unbiased sensor-space `(s, o)` + mass-anchored bounded CoM + 2-DOF base tilt → Stage 3B Parallel-Axis-shifted **Loewner-bounded 4×4 pseudo-inertia SDP** (with pure-NumPy Cholesky-SPD fallback) → B-chain asymmetric Stribeck + reflected rotor inertia (`armature`) |
| **Cartesian Impedance & Dual-Arm Admittance** | [cartesian_impedance/cpp/](cartesian_impedance/cpp/)<br>[cartesian_impedance/python/](cartesian_impedance/python/) | Zero-heap 1 kHz **C++17 (Eigen3)** implementation + synchronized **Python/NumPy** reference: Khatib dynamically consistent null-space projection, velocity feedforward damping, payload gravity + 3D wrist lever-arm feedforward, JTS-based collision softening (`alpha_coll`), and shared virtual-object 3D dual-arm cooperative admittance |

---

## System Architecture

```mermaid
flowchart TD
    A["3-Stage & Base-Optimized Excitation (200 Hz)<br/>1) Static Grid  2) Stribeck Sweeps  3) Base-Opt Fourier + 50% Cross-Speed"] --> P["Phase-Aligned Signal Preprocessing<br/>Zero-Phase Butterworth + 4th-Order Diff + Sync Averaging + Per-Run Tare"]
    P --> B["Dual-Chain Physically Consistent Identification<br/>Stage 3A: Sensor-Space (s,o) + Tilt/CoM  |  Stage 3B: Loewner SDP M(q) > 0  |  B-Chain: Asym Stribeck + Armature"]
    B --> C["1 kHz External Torque Observer<br/>tau_ext = (tau_JTS - o)/s - g(q)"]
    B --> D["Dynamically Consistent Null-Space<br/>N_dyn^T = I - J^T (J M^-1 J^T)^-1 J M^-1"]
    C --> E["Cartesian Impedance (C++17 / Python)<br/>6D Stiffness/Damping + Vel FF + Collision Softening + Payload Moment FF"]
    D --> E
    C --> F["Dual-Arm Cooperative Admittance<br/>Shared Virtual Object (dp_coop, dv_coop) + 6D Jacobian Wrench Decoupling"]
    F --> E
    E --> G["Joint Torque Command tau_cmd (CST)"]
```

---

## Synthetic Benchmark Highlights

On a synthetic 7-DOF benchmark with ~15% inertial perturbation from CAD, JTS gain/offset miscalibration, nonlinear Stribeck friction, and `0.18 N·m` Gaussian torque noise (`identification/demo_synthetic_identification.py`):

| Method | Held-Out Fourier Validation RMS (N·m) | Min Eigenvalue `λ_min(M(q))` over 100 Poses | Global `M(q) > 0` |
| :--- | :---: | :---: | :---: |
| CAD Prior Only (Unidentified) | `1.4036` | `+0.002803` | Yes (large torque error) |
| Unconstrained OLS | `0.0542` | **`-0.010544`** | **No (CRBA fails SPD)** |
| **3-Stage + Pseudo-Inertia Cholesky SPD** | **`0.0512`** | **`+0.001570`** | **Yes (100% physical)** |
| **Dual-Chain B1 (Stage 3A Tilt/CoM + Stage 3B Loewner SDP + B-Chain Asymmetric Stribeck & Armature)** | **`0.0752` (motor) / `0.1123` (A-chain)** | **`+0.001606`** | **Yes (tilt err `< 0.04°`)** |

---

## Quick Start

### 1. Generate & Audit 200 Hz Excitation Trajectories

```bash
python3 trajectories/generate_7dof_excitation.py \
  --config trajectories/config_generic_7dof.json \
  --out-dir trajectories/generated_200Hz \
  --optimize-base
```

### 2. Run End-to-End Synthetic Dynamics Identification Benchmark

```bash
python3 identification/demo_synthetic_identification.py
```

### 3. Build & Test the C++17 Cartesian Impedance Library

Requires `CMake >= 3.16`, a C++17 compiler, and `Eigen3 >= 3.3`:

```bash
cmake -S cartesian_impedance/cpp -B cartesian_impedance/cpp/build
cmake --build cartesian_impedance/cpp/build
ctest --test-dir cartesian_impedance/cpp/build --output-on-failure
```

### 4. Run Full Python Verification Suite (8/8 Tests)

```bash
python3 tests/test_all.py
```

### 5. Regenerate Paper-Style Identification Guide Figures & PDF

```bash
python3 docs/identification_guide/scripts/generate_guide_figures.py
python3 docs/identification_guide/scripts/md_to_pdf.py \
  --input docs/identification_guide/7dof_dynamics_identification_guide.md \
  --output docs/identification_guide/7dof_dynamics_identification_guide.pdf
```

---

## References

1. R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer US, 2008.
2. M. Gautier and W. Khalil, "Direct calculation of minimum set of inertial parameters of serial robots," *IEEE Transactions on Robotics and Automation*, vol. 6, no. 3, pp. 368–373, 1990.
3. J. Swevers, C. Ganseman, D. B. Tükel, J. De Schutter, and H. Van Brussel, "Optimal robot excitation and identification," *IEEE Transactions on Robotics and Automation*, vol. 13, no. 5, pp. 730–740, 1997.
4. B. Armstrong-Hélouvry, P. Dupont, and C. Canudas de Wit, "A survey of models, analysis tools and compensation methods for the control of machines with friction," *Automatica*, vol. 30, no. 7, pp. 1083–1138, 1994.
5. S. Traversaro, S. Brossette, A. Escande, and F. Nori, "Identification of fully physical consistent inertial parameters using optimization on manifolds," in *Proc. IEEE/RSJ Int. Conf. on Intelligent Robots and Systems (IROS)*, 2016, pp. 5446–5453.
6. P. M. Wensing, S. Kim, and J.-J. E. Slotine, "Linear matrix inequalities for physically consistent inertial parameter identification: A statistical perspective on the mass distribution," *IEEE Robotics and Automation Letters (RA-L)*, vol. 3, no. 1, pp. 60–67, 2018.
7. N. Hogan, "Impedance control: An approach to manipulation: Part I–III," *ASME Journal of Dynamic Systems, Measurement, and Control*, vol. 107, no. 1, pp. 1–24, 1985.
8. O. Khatib, "A unified approach for motion and force control of robot manipulators: The operational space formulation," *IEEE Journal on Robotics and Automation*, vol. 3, no. 1, pp. 43–53, 1987.
9. A. De Luca, A. Albu-Schäffer, S. Haddadin, and G. Hirzinger, "Collision detection and safe reaction with the DLR-III lightweight manipulator arm," in *Proc. IEEE/RSJ Int. Conf. on Intelligent Robots and Systems (IROS)*, 2006, pp. 1623–1630.
10. A. Albu-Schäffer, C. Ott, and G. Hirzinger, "A unified passivity-based control framework for position, torque and impedance control of flexible joint robots," *The International Journal of Robotics Research (IJRR)*, vol. 26, no. 1, pp. 23–39, 2007.
11. F. Caccavale, P. Chiacchio, A. Marino, and L. Villani, "Six-DOF impedance control of dual-arm cooperative manipulators," *IEEE/ASME Transactions on Mechatronics*, vol. 13, no. 5, pp. 576–586, 2008.
12. C. Ott, R. Mukherjee, and Y. Nakamura, "A hybrid system framework for unified impedance and admittance control," *Journal of Intelligent & Robotic Systems*, vol. 78, no. 3–4, pp. 359–375, 2015.

---

## License

MIT License — see [LICENSE](LICENSE).
