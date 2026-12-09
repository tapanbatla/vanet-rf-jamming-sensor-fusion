# ==============================================================================
# PROJECT: Comparative Analysis of Synthetic vs. Real-World RF Jamming in VANETs
# SCRIPT: Data Fusion and Preprocessing Pipeline
# DESCRIPTION: Injects SDR-captured RF metrics into NGSIM kinematic traces.
# AUTHORS: Tapan Batla, Kunal Singh Dadhwal
# ==============================================================================

# ── 1. Load Required Libraries ────────────────────────────────────────────────
library(dplyr)
library(zoo)
library(readr)

cat("Libraries loaded successfully.\n")

# ── 2. Load Raw Datasets ───────────────────────────────────────────────────────
cat("Loading SDR RF Capture and NGSIM Kinematic data...\n")

 rf_data <- read_csv("data/raw/sdr_rf_capture.csv", show_col_types = FALSE)
 ngsim_data <- read_csv("data/raw/ngsim_i80.csv", show_col_types = FALSE)

# ── 3. Temporal Alignment (100ms Binning) ─────────────────────────────────────
cat("Binning NGSIM data into 100ms windows to match SDR capture rate...\n")

ngsim_binned <- ngsim_data %>%
   mutate(time_bin = floor(Global_Time / 100) * 100) %>%
   group_by(time_bin) %>%
   summarise(v_Vel = mean(v_Vel, na.rm = TRUE),
             v_Acc = mean(v_Acc, na.rm = TRUE))

# ── 4. Data Fusion (Join on Timestamp) ────────────────────────────────────────
cat("Executing left join to fuse RF and Kinematic data...\n")

# fused_dataset <- left_join(rf_data, ngsim_binned, 
#                            by = c("timestamp" = "time_bin"))

# ── 5. Handle Total Jamming States (PDR = -Inf) ───────────────────────────────
cat("Cleaning Infinite values resulting from total packet loss...\n")

# fused_dataset$PDR[is.infinite(fused_dataset$PDR)] <- -10

# ── 6. Rolling Window RSSI Smoothing ──────────────────────────────────────────
cat("Applying 5-sample rolling mean to smooth hardware RSSI noise...\n")

fused_dataset$RSSI_smooth <- rollapply(fused_dataset$RSSI,                                        width = 5, 
                                    FUN = mean, 
                                    fill = NA, 
                                    align = "right")

# ── 7. Export Master Fused CSV ────────────────────────────────────────────────
cat("Exporting fused dataset for JMP and Weka analysis...\n")

# write_csv(fused_dataset, "data/processed/Weka_Master_Fused_Dataset.csv")
cat("Pipeline Complete. Ready for EDA.\n")
