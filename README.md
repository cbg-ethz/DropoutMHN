# DropoutMHN

This python package is an extension of the mhn package by the new model class of dropout Mutual Hazard Networks (dMHN). It was implemented with ChatGPT 6.3 Astra.
Use `run_dmhn.py` on a dataset to fit the MAP estimate of a dMHN model, sample the
posterior and save the results and figures. 


## Install

Open a terminal in the `DropoutMHN` folder. Use Python 3.12 and
a C compiler. On macOS, install the Command Line Tools with
`xcode-select --install` if needed. Substitute below if you use
Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
INSTALL_MHN_NO_CUDA=1 python -m pip install -e '.[dmhn]'
python -c 'from mhn import dMHN, dMHNOptimizer'
```

DropoutMHN uses the Python import name `mhn`. The last command checks the
installation and prints nothing on success. Keep this folder in place.
In a new terminal, return here and run
`source .venv/bin/activate`. On Linux, if Python expects Clang and you use
GCC, prefix the installation command with `CC=gcc CXX=g++ LDSHARED="gcc -shared"`.

## Run the analysis

Use a comma-separated file with one column per event and one row per
observed patient. Give each column a unique name. Include only binary 0/1
values, keep all-zero rows and omit identifiers. Supply the exact dropout
count separately. Patients who dropped out have no rows in the CSV.

```bash
python run_dmhn.py my-data.csv --dropout-count 123 --output my-results
```

Replace the file name and count for a different cohort. Choose a new or
empty output folder for each run. The fit uses the symsparse penalty and
five-fold cross-validation with the one-standard-error rule. To reuse a
known penalty strength, add `--lambda VALUE` to skip cross-validation.

### MALA defaults

| Option | Default | Meaning |
| --- | ---: | --- |
| `--seed` | 42 | Seed for fitting, sampling and plots |
| `--chains` | 4 | Independent chains |
| `--warmup` | 10000 | Discarded steps per chain |
| `--draws` | 100000 | Retained draws per chain |
| `--thin` | 5 | Proposals per retained draw |

This run makes 2,040,000 proposals including warmup and retains 400,000
draws in total. Allow time for sampling, diagnostics and the animation.
The exact state space grows exponentially with the number of events.
Use `python run_dmhn.py --help` for all options. The separate `dmhn-fit`
command and Python sampling API keep their own defaults.

### Results

Check `mala_diagnostics.passed` in `run_summary.json` before interpreting
the posterior. Every parameter must have rank-normalized R-hat below 1.01
and both bulk and tail effective sample sizes of at least 400. Undefined
diagnostics also fail. If a run fails, use `posterior_summary.csv` to
identify the affected parameters. The MAP fit is computed before sampling.

| File | Contents |
| --- | --- |
| `run_summary.json` | Fit, sampling settings, acceptance rates, step sizes and diagnostics |
| `model.json` | Fitted MAP model with dropout base rate |
| `log_parameters.csv`, `log_parameters.meta.json` | Log parameters and matching metadata |
| `rate_parameters.csv` | Base rates and multiplicative effects |
| `cross_validation.csv` | Fold scores and selected penalty, when using cross-validation |
| `posterior.npz` | Retained draws and sampler state for every chain |
| `posterior_summary.csv` | Parameter estimates, credible intervals and diagnostics |
| `parameters.png`, `posterior_intervals.png` | MAP matrix and central credible intervals, 90% by default |
| `hypercube.png`, `posterior_hypercube.gif` | MAP flows and flows from selected posterior draws |
| `posterior_hypercube.meta.json` | Plot layout and draw indices for each GIF frame |

The GIF groups similar draws together. Its frame order has no time interpretation.

To change the plotted interval without repeating the fit or sampling, run

```bash
python plot_dmhn.py intervals my-results/model.json my-results/posterior.npz \
  --interval 0.95 --output my-results/intervals95.png
```

## Tests

```bash
INSTALL_MHN_NO_CUDA=1 python -m pip install -e '.[all]'
python -m pytest -q
```

The optional constraints in `requirements-tested.txt` record versions tested
on Linux. 
