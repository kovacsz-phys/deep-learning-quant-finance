# Deep Learning in Quantitative Finance

A Python-based research and engineering project exploring neural networks and deep learning techniques for quantitative finance, derivative pricing, financial modelling, and computational methods.

The project combines mathematical finance, numerical methods, machine learning, and software engineering. Its initial focus is on learning analytical option-pricing functions using TensorFlow, with an emphasis on accuracy, financial constraints, reproducibility, and computational efficiency.

**Repository:** [kovacsz-phys/deep-learning-quant-finance](https://github.com/kovacsz-phys/deep-learning-quant-finance)

---

## Project Objectives

The main objectives are:

- Develop neural-network approximations of financial pricing models.
- Investigate how financial theory and no-arbitrage constraints can be incorporated into machine-learning architectures.
- Compare neural-network predictions against established analytical and numerical pricing methods.
- Explore deep learning applications in stochastic volatility, volatility surfaces, and financial time series.
- Evaluate computational performance and the potential for accelerated inference.
- Build reusable, tested Python components suitable for further research and integration with quantitative-finance software.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Deep learning | TensorFlow / Keras |
| Numerical computing | NumPy |
| Scientific computing | SciPy |
| Data processing | pandas |
| Machine learning utilities | scikit-learn |
| Visualization | Matplotlib |
| Testing | pytest |
| Development environment | Python virtual environment |
| Version control | Git / GitHub |

The initial implementation uses TensorFlow CPU. GPU acceleration is a separate investigation and is not assumed by the current implementation.

## Implemented Work

### M2 — Neural-Network Approximation of Black–Scholes Call Prices

**Status: Complete**

The first pricing experiment investigates whether a feed-forward neural network can accurately approximate the analytical Black–Scholes European call-option pricing function.

The analytical reference is:

\[
C=S N(d_1)-K e^{-rT}N(d_2),
\]

where

\[
d_1=
\frac{\ln(S/K)+(r+\frac{1}{2}\sigma^2)T}
{\sigma\sqrt{T}},
\qquad
d_2=d_1-\sigma\sqrt{T}.
\]

Here:

- \(S\): underlying asset price
- \(K\): strike price
- \(T\): time to maturity
- \(r\): continuously compounded risk-free interest rate
- \(\sigma\): volatility
- \(N(\cdot)\): standard normal cumulative distribution function

#### Synthetic dataset

The training dataset is generated from the analytical pricing formula.

The four input features are:

1. Log-moneyness: \(\log(S/K)\), sampled from \([-1,1]\).
2. Time to maturity: \(T\), sampled from \([0.05,5]\) years.
3. Risk-free interest rate: \(r\), sampled from \([-0.01,0.10]\).
4. Volatility: \(\sigma\), sampled from \([0.05,0.80]\).

The target is the normalized call price:

\[
y=\frac{C}{K}.
\]

The dataset generator supports reproducible experiments through explicit random seeds.

#### Neural-network architecture

The initial feed-forward network uses:

\[
4\rightarrow64\rightarrow64\rightarrow32\rightarrow1.
\]

It consists of:

- Four input features.
- Three fully connected hidden layers.
- ReLU hidden-layer activations.
- A sigmoid output activation.
- Adam optimization.
- Mean squared error as the training loss.

The network predicts a bounded fraction rather than directly predicting the option price.

#### Incorporating no-arbitrage constraints

A key experiment compares an unconstrained neural network with a model that incorporates theoretical Black–Scholes price bounds.

For a European call:

\[
L=\max(S-Ke^{-rT},0),
\qquad
U=S.
\]

The training target is transformed into:

\[
z=\frac{C-L}{U-L}.
\]

The neural network predicts:

\[
\hat z=\operatorname{sigmoid}(f_\theta(X)).
\]

The predicted option price is reconstructed as:

\[
\hat C=L+(U-L)\hat z.
\]

This construction enforces:

\[
L\leq\hat C\leq U.
\]

The experiment demonstrates the value of incorporating financial structure directly into the model rather than relying exclusively on unconstrained statistical approximation.

#### Training and evaluation

The training pipeline includes:

- Training, validation, and test datasets.
- Feature standardization fitted exclusively on training data.
- Early stopping with restoration of the best validation weights.
- Mean squared error, root mean squared error, and mean absolute error.
- Maximum absolute prediction error.
- No-arbitrage bound-violation diagnostics.
- Error analysis by moneyness.

The evaluation also compares predictions with analytical Black–Scholes prices.

#### Results

The constrained model was trained using 100,000 synthetic observations.

Test-set results:

| Metric | Constrained model |
|---|---:|
| Test observations | 15,000 |
| MSE | 0.0000008359 |
| RMSE | 0.0009143 |
| MAE | 0.0005841 |
| Maximum absolute error | 0.0101495 |
| Negative predictions | 0 |
| Lower-bound violations | 0 |
| Upper-bound violations | 0 |

All price predictions respect the imposed no-arbitrage bounds.

Compared with the unconstrained baseline, the constrained model achieved approximately:

- 93.5% lower MSE.
- 74.5% lower RMSE.
- 79.3% lower MAE.
- 50.9% lower maximum absolute error.

These results demonstrate that incorporating financial constraints can substantially improve neural-network pricing accuracy.

#### Diagnostic visualizations

The experiment generates:

- Training and validation loss curves.
- Predicted versus analytical Black–Scholes prices.
- Prediction errors versus log-moneyness.
- Prediction errors versus time to maturity.
- Absolute prediction-error distribution.
- Ten worst individual predictions, including a CSV report.

Generated figures are stored in:

```text
reports/figures/
```

These generated outputs are excluded from version control.

---

## Project Structure

```text
deep-learning-quant-finance/
│
├── data/
│   └── .gitkeep
│
├── examples/
│   └── visualize_black_scholes.py
│
├── models/
│   └── .gitkeep
│
├── reports/
│   └── figures/                 # Generated diagnostic plots
│
├── src/
│   └── quant_finance/
│       ├── __init__.py
│       ├── black_scholes.py
│       ├── data_generation.py
│       ├── evaluation.py
│       ├── models.py
│       ├── training.py
│       └── visualization.py
│
├── tests/
│   ├── test_black_scholes.py
│   ├── test_data_generation.py
│   ├── test_environment.py
│   ├── test_evaluation.py
│   ├── test_models.py
│   ├── test_training.py
│   └── test_visualization.py
│
├── .gitignore
├── pyproject.toml
└── README.md
```

## Installation

The project uses a Python virtual environment.

Clone the repository:

```bash
git clone https://github.com/kovacsz-phys/deep-learning-quant-finance.git

cd deep-learning-quant-finance
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Upgrade pip and install the project:

```bash
python -m pip install --upgrade pip

python -m pip install -e ".[dev]"
```


### M3 — Neural-Network Approximation of Heston Prices

**Status: In progress**

The objective of M3 is to develop a neural network that approximates European option prices under the Heston stochastic-volatility model. The analytical Heston implementation in the separate `quant-finance` C++ project serves as the reference pricing engine.

#### M3.1 — C++ Reference Engine Inspection

**Status: Complete**

The existing C++ implementation was inspected and selected as the deterministic reference for generating Heston option prices.

The model parameters are:

- \(v_0\): initial variance
- \(\kappa\): variance mean-reversion rate
- \(\theta\): long-run variance
- \(\xi\): volatility of variance
- \(\rho\): correlation between the asset and variance Brownian motions

The analytical engine uses characteristic-function-based Fourier integration. Its Monte Carlo implementation is available for independent numerical cross-checks.

#### M3.2 — Python/C++ Integration

**Status: Complete**

The analytical Heston pricing engine is exposed to Python through `pybind11`.

The integration consists of:

- `cpp/heston_bindings.cpp`: Python bindings.
- `setup.py`: setuptools extension configuration.
- `src/quant_finance/heston.py`: Python-facing API.
- `tests/test_heston.py`: automated integration and pricing tests.

The Python API is illustrated by the following example:

    from quant_finance import HestonParameters, heston_call, heston_put

    parameters = HestonParameters(
        initial_variance=0.04,
        mean_reversion_rate=2.0,
        long_run_variance=0.04,
        volatility_of_variance=0.30,
        correlation=-0.70,
    )

    call = heston_call(100.0, 100.0, 0.05, 0.02, 1.0, parameters)
    put = heston_put(100.0, 100.0, 0.05, 0.02, 1.0, parameters)

The extension is compiled against the existing C++ project. By default, the build expects that project at `~/projects/quant-finance`. An alternative location can be supplied through the `QUANT_FINANCE_CPP_DIR` environment variable.

The build requirements include `pybind11`, declared in the project's build-system dependencies.

Reference prices:

| Quantity | Reference value |
|---|---:|
| European call | 9.0595068947 |
| European put | 6.1625820141 |
| Put-call parity residual | 0.0 |

The 15 Heston-specific tests cover reference prices, put-call parity, invalid inputs, parameter validation, the zero-volatility-of-variance special case, and integration settings.

#### Remaining M3 Work

- M3.3 — Heston dataset design and sampling strategy.
- M3.4 — Synthetic dataset generation using the C++ reference engine.
- M3.5 — Neural-network architecture.
- M3.6 — Model training and hyperparameter experiments.
- M3.7 — Evaluation, financial constraints, and generalization.
- M3.8 — Visualization and error analysis.
- M3.9 — Inference performance benchmarking.
- M3.10 — Documentation, final testing, and milestone completion.

## Running the Tests

Run the complete test suite:

```bash
pytest -v
```

Validate patch formatting:

```bash
git diff --check
```

The original M2 Black–Scholes milestone was validated with 65 passing tests. Following the Heston integration, the combined project test suite contains 80 passing tests, including 15 Heston-specific tests.

## Running the Black–Scholes Experiment

Activate the virtual environment and run:

```bash
python examples/visualize_black_scholes.py
```

The experiment trains the constrained model, evaluates its performance, and generates diagnostic visualizations and a worst-predictions report.

## Development Roadmap

The project is being developed incrementally through independently testable milestones.

| Milestone | Subject | Status |
|---|---|---|
| M1 | Development environment and computational setup | Complete |
| M2 | Neural-network approximation of Black–Scholes option prices | Complete |
| M3 | Neural-network approximation of Heston stochastic-volatility prices | In progress (M3.1–M3.2 complete) |
| M4 | Volatility-surface modelling and comparison with conventional approaches | Planned |
| M5 | Deep learning for financial time-series modelling | Planned |
| Later milestones | Model deployment, inference optimization, and integration with quantitative-finance software | Planned |

Future work will investigate different neural-network architectures, model generalization, financial constraints, numerical accuracy, and computational performance.

## Research and Engineering Principles

The project follows several principles:

1. **Mathematical consistency:** neural-network outputs should respect relevant financial theory and pricing constraints.
2. **Numerical validation:** machine-learning predictions should be compared against analytical or numerical reference solutions.
3. **Reproducibility:** experiments should use controlled random seeds and documented configurations.
4. **Software quality:** reusable components should be modular, tested, and documented.
5. **Performance measurement:** computational improvements should be established through benchmarks rather than assumptions.
6. **Incremental development:** each milestone should be validated before moving to the next.

## License

No license has been assigned yet.

## M3.3 — Heston Dataset Design and Sampling Strategy

M3.3 implements the sampling and preprocessing infrastructure for training
neural networks to approximate Heston stochastic-volatility option prices.

### Input features

The model uses nine input features:

| Feature | Lower bound | Upper bound | Sampling |
|---|---:|---:|---|
| Log-moneyness, log(S/K) | -0.30 | 0.30 | Linear |
| Maturity, T | 0.05 | 5.00 | Logarithmic |
| Risk-free rate, r | -0.01 | 0.10 | Linear |
| Dividend yield, q | 0.00 | 0.08 | Linear |
| Initial variance, v0 | 0.005 | 0.16 | Logarithmic |
| Mean-reversion rate, kappa | 0.30 | 5.00 | Logarithmic |
| Long-run variance, theta | 0.005 | 0.16 | Logarithmic |
| Volatility of variance, xi | 0.05 | 1.00 | Logarithmic |
| Correlation, rho | -0.95 | 0.95 | Linear |

Positive parameters with wide dynamic ranges are sampled in logarithmic
coordinates. All features can subsequently be normalized to [-1, 1].

### Sampling methodology

The implementation uses scrambled Sobol low-discrepancy sequences from
`scipy.stats.qmc`. Independent scramble seeds are used for the training,
validation, and test datasets to ensure reproducibility while avoiding
reuse of the same sequence.

The planned dataset contains:

| Split | Samples |
|---|---:|
| Training | 65,536 |
| Validation | 8,192 |
| Test | 8,192 |
| Total | 81,920 |

All sample counts are powers of two, allowing the use of Sobol's
`random_base2()` method.

### Feller condition

The Feller condition,

\[
2\kappa\theta \geq \xi^2,
\]

is evaluated for every sample. It is used as a diagnostic rather than
a filtering criterion. Both Feller-satisfying and Feller-violating
parameter combinations are retained.

For the initial full-size sampling experiment, approximately 55.45%
of training samples satisfy the condition and 44.55% violate it.
Validation and test proportions are consistent with the training set.

### Implementation

- `src/quant_finance/heston_dataset.py`
- `tests/test_heston_dataset.py`

The implementation provides reproducible sampling, configurable parameter
bounds, feature normalization and inverse normalization, independent
dataset splits, and Feller-condition diagnostics.

The dataset input design is complete. Reference Heston option prices
will be generated in the next milestone, M3.4, using the C++ pricing engine.

### Validation

M3.3-specific tests: 34 passed.

Complete project test suite: 114 passed.
