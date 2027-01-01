# Stability Evaluation via Distributional Perturbation Analysis

## Run

To generate [Figures 2–5](https://arxiv.org/pdf/2405.03198v1#page=8) with [uv](https://docs.astral.sh/uv/), run the following command from the repository root.

```sh
uv run --python 3.12.8 run.py
```

Alternatively, use Python 3.12 and pip.

```sh
python -m pip install -r requirements.txt
python run.py
```

Both commands save PDF, PNG and CSV files in `results/original/` and `results/corrected/`. Append `--figures 5 --version corrected` to run only the corrected version of Figure 5.

## Files

- [run.py](run.py) runs the experiments. On macOS, double-click [Run.command](Run.command) to launch them.
- [original/](original/) and [corrected/](corrected/) contain the two solver implementations.
- [models.py](models.py) defines the classifiers. [experiments.py](experiments.py) sets up each experiment.
- [data/](data/) contains the California ACS Income sample for Figure 5.
- [plots.py](plots.py) generates the figures.
- [test_release.py](test_release.py) contains the numerical tests.
