# Hardware-Aware Performance Analysis of Spiking and Convolutional Neural Networks for FPGA-Based Event Vision Sensors

Code, per-run results and measurement files for the paper
**"Hardware-Aware Performance Analysis of Spiking and Convolutional Neural Networks for FPGA-Based Event Vision Sensors"**
(D. Sai Charan, Mayur V. Katwe, Bhavana Agrawal, Chih-Peng Li; National Institute of Technology Raipur, India, and National Sun Yat-sen University, Taiwan).

## Overview

The crossover timestep T\* is the number of timesteps at which a spiking neural network (SNN) costs as much as its matched convolutional neural network (CNN). The paper measures it on an FPGA (XCZU5EG, PYNQ-ZU board, 100 MHz) with four int8 inference engines: dense CNN, dense SNN, zero-skip SNN and zero-skip CNN, for three network widths (S, M, L). Datasets: DVS128 Gesture (board), N-MNIST (board) and CIFAR10-DVS (software accuracy).

Main results (DVS128 Gesture):
- Latency crossover T\* = 2.0 to 2.4 against the dense CNN and 1.6 to 1.8 against the zero-skip CNN.
- At T = 16 the SNN is 2.4 to 3.9 percentage points more accurate than the reference CNN.
- All 15 trained networks match an integer reference model bit for bit on the 288 test recordings.
- FPGA energy is estimated from Vivado power analysis, not measured with a meter on the board.

## Where the results are

| Paper part | Folder |
|---|---|
| DVS128 Gesture models, training and accuracy | `code/`, `results/` |
| N-MNIST models, training and accuracy | `code_nmnist/`, `results_nmnist/` |
| GPU energy and latency, CPU latency | `measure/` |
| Paired tests, controls, accuracy and cost analysis | `analysis/` |
| FPGA engines (RTL) | `hardware/rtl/` (dense), `hardware/rtl_zs/` (zero-skip SNN), `hardware/rtl_zc/` (zero-skip CNN) |
| Engine resource reports | `hardware/results_engine/` |
| Board logs (288 recordings per engine) | `board_logs/` |
| FPGA neuron slices (single-neuron power and timing study) | `hardware/fpga_slices/`, `hardware/results/` |
| Headline claims and their evidence | `CLAIMS.md`, `results_summary.csv` |

`ops/` and `code_nmnist/fpga_nmnist/` hold supporting and exploratory code that is not used for the paper's results.

## Setup

- Python 3 and PyTorch; install the packages in `requirements.txt`.
- Training and accuracy runs: a cloud GPU (Tesla T4). The GPU clock varied between 795 and 1590 MHz and is logged for every reading.
- FPGA: Vivado, device xczu5eg (Zynq UltraScale+). The engines run on the PYNQ-ZU board; the Arm processing system loads the weights and one test recording through AXI-lite registers and reads the result.

## FPGA slices (`hardware/fpga_slices/`)

Matched single-neuron slices: an 8-bit multiply-accumulate (CNN) against a spike-gated 8-bit add (SNN), with the testbench `tb_slices.sv`, the Vivado script `run_slice.tcl`, the driver `run_all.py` and the crossover calculation `tstar_r4.py`. Run `python run_all.py` inside the Vivado Tcl shell, then `python tstar_r4.py`. Power comes from Vivado power analysis with explicit switching activity; static power and memory are excluded.

## Reproducibility notes

- Accuracies are the last epoch of three seeds; the seeds change initialisation and data order, not the data.
- The reference CNN of each DVS128 width is chosen on a 20% validation split of the training recordings (not subject-disjoint).
- Latencies in the paper use the on-chip cycle counter at 100 MHz. The wall-time line in `out_zs288.txt` is measured differently from the other logs and is not comparable.
- T = 1 was run on the board for width S only.
- Energy values for the FPGA are estimates; the power analysis was not run for width L.
