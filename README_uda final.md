# UDA EUT-AHP model

Python code for the article "China's UDA Warfare Capabilities in the Indian Ocean Region: An Expected Utility Analysis of Strategy and Mission Effectiveness".

The script computes AHP function weights, search-theory probabilities, net expected utility for four options (SSN, SSK, glider fleet, survey vessels), the Monte Carlo simulation (20,000 runs per scenario, triangular distributions), rank correlations and the sensitivity tests.

## Requirements
- Python 3.13
- NumPy 2.5

## Run
    python uda_eut_ahp_model.py

The random seed is fixed at 2026 for reproducibility.

## Parameters
Only the glider fleet size (12) and speed (0.49 knots) come from a source (Wong 2020). All other parameters are the author's assumptions; their baseline and low-high ranges are in Tables 6 and 7 of the article and at the top of the script.

## Licence
MIT (add a LICENSE file when creating the repository).
