# VANET Multi-Source RF Jamming Detection & Sensor Fusion

A multi-source sensor fusion and data mining framework for distinguishing physical-layer **IEEE 802.11p V2X RF jamming** (reactive and constant) from benign highway congestion and urban multipath fading.

---

## Overview

Physical-layer RF jamming disrupts safety-critical V2X communications by elevating the noise floor and saturating the shared DSRC wireless medium. Relying solely on link metrics such as Signal-to-Noise Ratio (SNR) or Packet Delivery Ratio (PDR) creates ambiguity between adversarial interference and normal traffic congestion.

This repository resolves that ambiguity by synchronizing **microscopic highway vehicle kinematics** with **real-world V2I telemetry** and **Software-Defined Radio (SDR) spectral scans** at **100 ms resolution** in R, then benchmarking supervised and unsupervised learning models in **Weka** and **JMP Pro**.

### Key Verified Results
- **Multi-Source Sensor Fusion (N = 437 aligned instances):** Synchronizes U.S. DOT FHWA NGSIM I-80 trajectories (`1,180,598` raw rows filtered to `Vehicle_ID = 2`, `437` frames), Huawei MRC V2I measurements (`3,033` rows), and active/passive SDR spectral scans (`30,000` active `5805 MHz` + `2,389` passive `2412 MHz` rows) across `Normal (145)`, `Reactive (145)`, and `Constant (147)` classes.
- **Supervised Classification (10-fold stratified CV):**
  - **Random Forest (100 trees):** Jumps from **85.60%** (`ROC-AUC 0.964`, `Kappa 0.7840`) on the 3,000-instance Synthetic baseline to **98.63%** (`431/437`, `ROC-AUC 1.000`, `Kappa 0.9794`, `0.000` Normal FP rate) on the Fused Real-World dataset.
  - **J48 Decision Tree (C4.5):** Improves from **87.10%** (`40` leaves, `79` nodes) on Synthetic data to **98.40%** (`430/437`, `ROC-AUC 0.993`, `Kappa 0.9760`) while compressing tree complexity 4x down to **10 leaves and 19 nodes**.
- **Unsupervised Clustering & Association Mining:**
  - **DBSCAN:** Eliminates 1-cluster synthetic collapse (`66.67%` clustering error / `2,000/3,000` misassigned) down to **3 clean clusters** at `eps = 0.368` with **87.4% accuracy** (`382/437`, `12.59%` error) and zero Normal misassignments.
  - **Apriori Rules (`100%` confidence):** Extracts interpretable spectral-kinematic signatures linking noise floor (`> -95 dBm` Normal split), RSSI, and packet blackout (`PDR = Very_Low`) directly to vehicle speed and acceleration dynamics.

---

## Sensor Fusion Architecture

![End-to-End Sensor Fusion Architecture](assets/sensor_fusion_architecture.png)

### Preprocessing Pipeline (`scripts/R_FUsion.R`)
1. **Temporal Binning (`dplyr`):** Bins NGSIM `Global_Time` into `100 ms` windows (`floor(Global_Time / 100) * 100`) and computes per-bin mean velocity (`v_Vel`) and acceleration (`v_Acc`).
2. **Asynchronous Join:** Left-joins binned kinematics onto SDR RF timestamps (`left_join(..., by = c("timestamp" = "time_bin"))`).
3. **Total Jamming Imputation:** Replaces `-Inf` PDR states caused by 100% packet blackout with a deterministic floor value of `-10`.
4. **Hardware Noise Smoothing (`zoo`):** Applies a 5-sample right-aligned rolling mean (`zoo::rollapply(..., width = 5, align = "right")`) on RSSI to suppress transient multipath spikes while preserving jamming edges.

---

## Experimental Benchmarks

![Supervised Classification Benchmarks & Confusion Matrix](assets/classifier_benchmarks.png)

### 10-Fold Stratified Cross-Validation Summary (Weka)

| Model | Dataset | Instances | Accuracy | Kappa | Weighted F1 | ROC-AUC | Normal (Class 1) FP | Complexity / Error |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Forest (100 trees)** | **Fused Real-World** | 437 | **98.63%** (`431/437`) | **0.9794** | **0.986** | **1.000** | **0.000 (0%)** | MAE `0.0173`, RMSE `0.0814` |
| **J48 Decision Tree (C4.5)** | **Fused Real-World** | 437 | **98.40%** (`430/437`) | **0.9760** | **0.984** | **0.993** | **0.000 (0%)** | `10` leaves, `19` nodes (`0.01 s`) |
| J48 Decision Tree (C4.5) | Synthetic IEEE 802.11p | 3,000 | 87.10% (`2,613/3,000`) | 0.8065 | 0.871 | 0.963 | 0.002 | `40` leaves, `79` nodes (`0.02 s`) |
| Random Forest (100 trees) | Synthetic IEEE 802.11p | 3,000 | 85.60% (`2,568/3,000`) | 0.7840 | 0.856 | 0.964 | 0.002 | MAE `0.1044`, RMSE `0.2508` |

---

## Unsupervised Clustering, Decision Splits & Apriori Rules

![DBSCAN Clustering, J48 Tree Splits & Apriori Rules](assets/dbscan_apriori_analysis.png)

- **J48 Root Threshold:** `Noise > -95 dBm` isolates **145/145 Normal** samples cleanly (`0%` false positives). Subtrees below `-95 dBm` combine `Noise <= -102 dBm`, `RSSI <= -89 dBm`, `v_Vel > 18.06 ft/s`, and `v_Acc` splits (`-0.27` and `0.04 ft/s²`) to separate Constant and Reactive jamming.
- **Top 100%-Confidence Apriori Rules (Fused Master):**
  - `Noise Floor > -91.2 dBm` → **Normal Traffic** (`Lift: 3.01`)
  - `Noise Floor in [-96.0, -94.8] dBm` → **Constant Jammer** (`Lift: 2.97`)
  - `RSSI > -45 dBm AND Noise < -100 dBm` → **Reactive Jammer** (`Lift: 2.21`)

---

## Repository Structure

```text
vanet-rf-jamming-sensor-fusion/
├── assets/
│   ├── sensor_fusion_architecture.png
│   ├── classifier_benchmarks.png
│   └── dbscan_apriori_analysis.png
├── data/
│   ├── real_world/
│   │   ├── Weka_Master_Fused_Dataset.csv         # Final aligned dataset (N = 437)
│   │   ├── Huawei_MRC_V2I_measurement_data.csv   # Empirical V2I baseline (3,033 rows)
│   │   ├── ngsim_processed/                      # Binned/discretized ARFF & CSV files
│   │   └── spectral_scan/                        # SDR active (5805 MHz) & passive (2412 MHz) captures
│   └── synthetic/
│       ├── Dataset_1.csv / Dataset_2.csv         # IEEE 802.11p simulation baselines (N = 3,000)
│       └── *.jmp                                 # JMP Pro tables
├── scripts/
│   └── R_FUsion.R                                # dplyr + zoo temporal fusion pipeline
├── .gitignore
└── README.md
```

> **Note on Raw NGSIM Trajectory Logs:** The raw FHWA NGSIM I-80 trajectory files (`trajectories-0750am-0805am.csv` / `.txt`, `>125 MB`) exceed GitHub's single-file limit and are excluded via `.gitignore`. All downstream processed, fused, and Weka/JMP-ready datasets (`N = 437` fused, `N = 3,000` synthetic) are included directly under `data/`.

---

## Getting Started

1. **Run the R Fusion Pipeline:**
   ```r
   install.packages(c("dplyr", "zoo", "readr"))
   source("scripts/R_FUsion.R")
   ```
2. **Reproduce Weka Benchmarks:**
   - Load `data/real_world/Weka_Master_Fused_Dataset.csv` (ensure `Scenario` is nominal) in **Weka Explorer** with **10-fold stratified CV**.
   - Run `trees.J48` (`-C 0.25 -M 2`) and `trees.RandomForest` (`-I 100`).
   - Run `clusterers.DBSCAN` (`-E 0.368 -M 5` for optimized fused separation) and `associations.Apriori` on discretized features (`data/real_world/ngsim_processed/Pre_Processed.arff`).

---

## Collaborators
- **Tapan Batla** — Pipeline architecture, multi-source R alignment, Weka benchmarking
- **Kunal Singh Dadhwal** — Dataset curation, clustering & association rule evaluation
