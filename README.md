# Master's Thesis: A Computational Framework for Simulating Endothelial Cell Dynamics

This repository contains the complete body of work for the Master's Thesis by Guido Putignano. The project focuses on the design, implementation, and application of a multi-faceted computational framework to model, simulate, and analyze the complex behavior of endothelial cell monolayers. It integrates experimental data, advanced image processing, mathematical modeling, and a sophisticated agent-based simulation to investigate cellular responses to mechanical stress, senescence, and other stimuli.

---

## Target-specific conditioning (paper, 2026)

The package [`conditioning/`](./conditioning) holds the model and the design of the paper
*A Model Predictive Control Platform for Target-Specific Shear Conditioning of Endothelial Monolayers on Blood-Contacting Devices*:

- `observations.py`: every published value used (Stefopoulos 2022, Robotti 2014, Wu 2021, same chamber),
  with its source, how it was read, its standard error and reading resolution, and its role (98 training
  values, 4 held out);
- `model.py` and `_kernel.py`: the monolayer-state model (cells ordered along or across the flow, collapse
  after shear changes, junction damage, cell retention), with a bound and a reason for every parameter,
  compiled with numba;
- `calibrate.py`: least squares with no priors or penalties, posterior ensemble (adaptive Metropolis),
  profiles, bound checks, leave-out and sensitivity refits; `bill.py`: refits with each rule removed,
  changed or added;
- `design.py`: design for a target shear with no weights, penalties or tolerances: step, ramp and
  two-level paths within the calibrated shear range, scored by the posterior mean of the worst
  covered, connected and matched fraction over the use window, chosen by the one-standard-error rule;
  the key claims K1-K4;
- `closed_loop.py`: shrinking-horizon control with imaging feedback against held-out simulated monolayers;
- `device.py`: the HVAD inflow cannula with the shear bands and areas of Ghodrati et al. 2020;
- `leaveout_switch.py`: leave-out tests with the switch interval refitted; `design_checks.py`: the design map
  under other definitions of readiness and with the 1.4-4 Pa switch interval as a mixture; `supporting.py`:
  the supporting numbers the paper quotes, derived from the stored results and short model runs;
- `run_all.py`: reproduces every result in `results/conditioning/` from the published values:

  ```
  python -m conditioning.run_all             # all parts in order; --list shows them, --parts runs some
  ```

  (parts can run in separate processes; see the module docstring).

`results/conditioning/README.md` describes every results file. The comparison of twelve candidate model
structures (Supplementary Table S3) is in [`candidates/`](./candidates), outside the package, which never
imports it. Its table is `results/conditioning/candidates.json`, which `run_all` does not write;
`python -m candidates.check` evaluates every row at its stored optimum (see `candidates/README.md`).

Tests: `python -m pytest tests`. The earlier receding-horizon controller in
`endothelial_simulation/control/mpc_controller.py` (single relaxation toward shear-dependent targets,
senescent-cell ladder, tessellation) is kept for the thesis record and is not used by the paper.

##  Workflow Overview

The project follows a structured workflow, where each component builds upon the last:

1.  **Data Acquisition**: Utilizes experimental data from real-world microscopy.
2.  **Image Processing**: Raw image data is processed through a pipeline to extract quantitative metrics.
3.  **Mathematical Modeling**: Insights from the processed data and scientific literature are used to develop mathematical models of cell behavior.
4.  **Agent-Based Simulation**: The models are integrated into a powerful simulation framework to run complex *in silico* experiments.

## Key Components

This repository is organized into four primary components, each located in its own directory.

### 1. 🗂️ Data (`/data`)

This directory contains information regarding the experimental data used to inform and validate the models. The A1 images and notes come from experiments of N. Chala (ETH Zurich, December 2021), received through C. Giampietro. The flow3 and flow5 images come from the experiments of X. Wu (Wu et al. 2021).

> For detailed information on the dataset, its source, associated publications, and access restrictions, please see the dedicated **[data/Costanza/README.md](./data/Costanza/README.md)**.

### 2. 🖼️ Imaging Pipeline (`/Imaging`)

A collection of Jupyter notebooks designed for the processing and analysis of raw microscopy images. This pipeline handles the crucial steps of converting 3D image stacks into 2D projections, segmenting cells, and performing quantitative analysis.

> The pipeline is optimized for Google Colab to leverage GPU acceleration. For a full explanation of the workflow, see the **[Imaging/README.md](./Imaging/README.md)**.

### 3. 📈 Mathematical Models (`/models`)

This directory houses a series of Python scripts that implement various mathematical models developed during the research. These include:
- Deterministic and stochastic models of cell population dynamics.
- Models for cellular senescence and the effects of senolytic treatments.
- Formulations for temporal dynamics in response to shear stress.

These models form the theoretical foundation for the main simulation framework.

### 4. 🔬 Endothelial Simulation Framework (`/endothelial_simulation`)

The core of this thesis project. It is a powerful, agent-based simulation environment built in Python. It is designed to be modular and extensible, allowing for the simulation of complex, emergent behaviors in endothelial cell monolayers.

Key features include an event-driven architecture, Model Predictive Control (MPC) capabilities, and extensive visualization tools.

> For a comprehensive guide to the framework's architecture, features, and usage instructions, please refer to the **[endothelial_simulation/README.md](./endothelial_simulation/README.md)**.

## 📂 Repository Structure

Here is a breakdown of the key directories and their purpose within the project:

| Directory | Description |
| :--- | :--- |
| **`/data`** | Contains the datasets used for the project, with documentation on origin and access. |
| **`/docs`** | Holds supplementary documentation and figures generated for the thesis manuscript. |
| **`/endothelial_simulation`** | The primary simulation framework, a self-contained Python module for running agent-based models. See the [detailed README](./endothelial_simulation/README.md). |
| **`/Imaging`** | The complete pipeline for processing and analyzing microscopy images. See the [detailed README](./Imaging/README.md). |
| **`/models`** | A collection of Python scripts implementing the core mathematical models of cell dynamics (population, senescence, temporal response). |
| **`/notebooks`** | Jupyter notebooks for exploratory data analysis, model prototyping, and generating specific plots. |
| `requirements.txt` | A list of all Python packages required to run the project. |

---

## Getting Started

### Prerequisites

- Python 3.8+
- `pip` for package management

### Installation

Clone the repository and install the required dependencies from the root directory:

```bash
git clone <repository-url>
cd Master-s-Thesis
pip install -r requirements.txt
```

### Running the Simulation

The main simulation can be executed by running the `main.py` script within the `endothelial_simulation` module. Ensure you have configured your desired parameters in `endothelial_simulation/config.py`.

```bash
python -m endothelial_simulation.main
```

For more detailed instructions, please consult the simulation's README file.

## Contact
For questions contact guido.putignano@bioergotech.org
