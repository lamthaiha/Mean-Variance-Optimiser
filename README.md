# Mean-Variance-Optimiser

# Portfolio Optimisation Framework

One-paragraph summary of what this does and what problem it solves.

## Structure of this repo

portfolio-optimiser/
│
├── README.md                   
│
├── data/
│   └── universe.csv            # Optional sample data so it runs without setup
│
├── portfolio/                  # Core Python package
│   ├── __init__.py
│   ├── data.py                 # Data fetching and preprocessing
│   ├── estimators.py           # Return and covariance estimators
│   ├── optimiser.py            # All optimisation methods (MVO, risk parity, etc.)
│   ├── constraints.py          # Constraint builders (long-only, turnover, sector)
│   └── analytics.py            # Performance metrics, Sharpe, drawdown, attribution
│
├── notebooks/
│   ├── 01_theory_and_mvo.ipynb         # Pedagogical: explain the math, show basic MVO
│   ├── 02_estimation_problem.ipynb     # Show instability, then fix it with shrinkage
│   ├── 03_black_litterman.ipynb        # BL model with worked example
│   ├── 04_risk_parity.ipynb            # Risk parity vs MVO comparison
│   └── 05_backtesting_comparison.ipynb # Full walk-forward backtest of all methods
│
├── tests/
│   └── test_optimiser.py       # Basic unit tests — shows engineering maturity
│
└── requirements.txt

## Features
- Bullet list of what's implemented

## Theoretical Background
- 2–3 sentences on MVO, why naive MVO fails, what this adds

## Quick Start
- pip install + 5-line usage example that actually runs

## Portfolio

### data.py
- Fetch price data from Yahoo Finance
- Clean it (handle missing data, delistings, insufficient history)
- Compute returns (simple and log)
- Provide a clean, validated DataFrame ready for the estimators layer
- Handle edge cases gracefully with informative errors
### estimators.py
- Sample mean and sample covariance (baseline)
- Ledoit-Wolf shrinkage covariance
- James-Stein shrinkage for returns
- Black-Litterman expected returns
- Exponentially weighted covariance (more weight on recent data)
### optimiser.py
- Minimum variance portfolio
- Maximum Sharpe portfolio
- Efficient frontier solver
- Risk parity (equal risk contribution)
- Maximum diversification portfolio
### constraints.py
- Long-only
- Box constraints (min/max per asset)
- Sector/group constraints
- Turnover constraints (vs a previous portfolio)
- Factor neutrality constraints
### analytics.py
- Annualised return, volatility, Sharpe, Sortino
- Maximum drawdown and recovery time
- Rolling Sharpe
- Factor exposure decomposition
- Portfolio turnover

## Notebooks
- Table: notebook name | what it covers | key insight demonstrated

## Methods Implemented
- Table: method | when to use it | key assumption

## Results
- Screenshot or table of your backtest — Sharpe ratios across methods