# Energy-Latency Search Benchmark

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

A clean, fair comparison of **Random Search**, **Grid Search**, and **Constrained Bayesian Optimization** on a 2D energy-latency configuration-tuning problem: find the lowest-energy setting that meets a strict latency limit using as few evaluations as possible.

---

## Description

This repository demonstrates how different black-box optimization strategies navigate a constrained design space under a strict evaluation budget (`30 evaluations`). Using two tunable parameters (`x` and `y` bounded between `0` and `1`), the objective is to minimize **Energy** while keeping **Latency** at or below a maximum threshold (`L_MAX = 50.0`).

```text
Latency(x, y) = 80 - 35x - 20y + 10xy
Energy(x, y)  = 100 + 30x^2 + 20y^2 - 15xy
```

Without the latency limit, the lowest-energy point sits at `(0, 0)`, which violates the speed constraint. As a result, the true constrained optimum lies directly along the feasibility boundary (`Energy = 113.159` at approximately `(0.629, 0.584)`).

> **Research Inspiration:** This toy problem was inspired by *ECO: Energy-Oriented Configuration Optimization for Attention-FFN Disaggregated LLM Serving* (arXiv:2610.08373, 2026). It is **not** a reproduction of that work: ECO searches a hierarchical, noisy, real-hardware configuration space with a structure-aware prior, whereas this project uses a smooth two-variable synthetic function to clearly illustrate how constrained optimization behaves.

### Methods Compared (30 Evaluations Each)

* **Random Search:** Samples 30 uniform random points across the `[0, 1] x [0, 1]` space.
* **Grid Search:** Evaluates the midpoints of a deterministic `6 x 5` grid (30 points total).
* **Constrained Bayesian Optimization (cEI):** Starts with 10 random evaluations, followed by 20 guided picks. Two Gaussian Processes (one for Energy, one for Latency) with an RBF kernel (fixed length scale `0.3`) score 5,000 random candidates per step by multiplying *Expected Improvement* by the *Probability of Feasibility*.

---

## Benchmark Results & Visuals

Across **30 random seeds** with a budget of **30 evaluations**, Constrained Bayesian Optimization consistently converges close to the true optimum (measured by **Regret** = best feasible energy found minus true optimum energy):

| Method | Median Regret | Mean Regret | Worst Run |
| :--- | :---: | :---: | :---: |
| **Random Search** | `2.27` | `2.78` | `8.38` |
| **Grid Search (6x5)** | `0.72` | *(deterministic)* | — |
| **Constrained Bayesian Optimization** | **`0.013`** | **`0.013`** | **`0.035`** |

*Note: All runs across all seeds successfully found at least one feasible point.*

### Convergence Over 30 Evaluations (30 Seeds)
![Convergence Plot](convergence.png)

### Spatial Search Trajectories (Single Seed)
Where each method looks on the energy-latency landscape (darker background = lower energy; grey region = infeasible latency):
![Search Paths](search_paths.png)

---

## Getting Started

### Dependencies

* **Python:** Version 3.8 or higher
* **Operating System:** Windows, macOS, or Linux (configured with Matplotlib's `Agg` backend for headless execution—no display server required)
* **Python Libraries** (listed in `requirements.txt`):
  * `numpy`
  * `scipy`
  * `matplotlib`

### Installing

1. Clone this repository or download the project files into a single directory:
   ```bash
   git clone https://github.com/hashmat-shaik/Energy-Latency-Search-Benchmark.git
   cd Energy-Latency-Search-Benchmark
   ```

2. *(Optional)* Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

### Project Structure

```text
├── benchmark.py        # Core experiment: runs all three methods, prints results, saves convergence.png
├── visualize.py        # Generates heat-map figure of where each method evaluated (search_paths.png)
├── first_version/      # Original prototype scripts (see NOTE.md inside folder)
├── requirements.txt    # Python package dependencies
├── convergence.png     # Multi-seed regret convergence plot
└── search_paths.png    # Single-seed spatial landscape plot
```

### Executing Program

* **Step 1: Run the multi-seed benchmark**
  Runs 30 seeds of Random Search and Constrained Bayesian Optimization alongside Grid Search, prints the summary table to your terminal, and saves `convergence.png`:
  ```bash
  python benchmark.py
  ```

* **Step 2: Generate the search landscape visualization**
  Imports the problem setup from `benchmark.py` and generates `search_paths.png`:
  ```bash
  python visualize.py
  ```

---

## Help & Limitations

### Common Troubleshooting
* **`ModuleNotFoundError: No module named 'benchmark'`**: Ensure you run `python visualize.py` from inside the root repository folder where `benchmark.py` lives.
* **No pop-up plot windows**: Both scripts save PNG images (`convergence.png` and `search_paths.png`) directly to the project directory rather than opening interactive GUI windows.
* **Customizing parameters**: Edit the constants at the top of `benchmark.py` (`L_MAX`, `BUDGET`, `N_INIT`, `N_SEEDS`) to test different budgets or constraints.

### Current Limitations
* The objective and constraint functions are smooth, noise-free, and 2D, so Bayesian Optimization outperforming grid/random search is expected—this demonstrates the method working rather than a new algorithmic finding.
* Gaussian Process hyperparameters (such as kernel length scale) are fixed rather than learned online.
* Grid Search produces a single deterministic value and therefore has no variance across seeds.
* Single-seed plots (`search_paths.png`) can flatter or penalize stochastic methods; always rely on the 30-seed plot (`convergence.png`) for performance conclusions.
* *Planned future extensions:* Adding measurement noise, tighter latency thresholds, higher-dimensional search spaces, and online GP hyperparameter tuning.

---

## Authors & AI Assistance

* **Project Author:** Hashmat Shaik
* **Authorship & AI Transparency:**
  * **Written by me:** The problem formulation, the initial Bayesian Optimization implementation (Gaussian Processes, Expected Improvement, and probability of feasibility), and the initial random/grid search prototypes preserved in `first_version/`.
  * **Written with AI assistance (Claude):** Refactoring and vectorizing `benchmark.py` and `visualize.py` so all methods share identical constraints, budgets, and random seeds, as well as generating the multi-panel figures. All code was reviewed, executed, and verified by the author.

## Version History

* **0.2**
  * Vectorized Gaussian Process calculations and unified evaluation budgets/seeds across all methods in `benchmark.py`
  * Added side-by-side landscape trajectory visualization (`visualize.py`)
* **0.1**
  * Initial Release: Standalone prototype scripts preserved in `first_version/`

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.

## Acknowledgments

* Inspired by *ECO: Energy-Oriented Configuration Optimization for Attention-FFN Disaggregated LLM Serving* (arXiv:2610.08373, 2026).
* Implemented from scratch using only NumPy, SciPy, and Matplotlib without external Bayesian optimization frameworks.
