# Personalized Cycling Training Plans

This repository contains the source code for the paper **"Data-driven computational framework for personalized training plans in cycling"**.

It implements a modular computational framework designed to automate the generation of personalized training plans. The system bridges the gap between predictive analytics and prescriptive decision-making by using longitudinal sensor data (power output and heart rate).

## Features

The framework consists of three main components:
1.  **Continuous Performance Monitoring:** Deriving a submaximal performance metric ($PO@HR_{target}$) to bypass invasive laboratory testing.
2.  **Predictive Modeling:** Using regression architectures (Lasso, Random Forest, XGBoost, and [RaFFLE](https://github.com/STAN-UAntwerp/fast-model-trees)) to model the dose-response relationship between training load and performance.
3.  **Prescriptive Optimization:** Using Differential Evolution to generate optimized training prescriptions (duration, intensity, and distribution).

## Installation

This project is managed using `uv`. To set up the environment and install dependencies (Python ≥ 3.13), run:

```bash
# Install uv if you haven't already
pip install uv

# Sync dependencies and create virtual environment
uv sync
```

## Data Acquisition

This project utilizes data from the [GoldenCheetah OpenData Project](https://github.com/GoldenCheetah/OpenData). To download the dataset and preprocess the relevant athlete files, run:

```bash
python get_opendata.py
```
