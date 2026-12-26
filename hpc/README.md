# HPC: CMA-ES vs L-BFGS vs Adam over λ

One job builds the suite, runs the three optimizers and writes the report:

```bash
mkdir -p hpc/logs
sbatch hpc/lambda_suite.slurm
```

It uses the `lambda_confirm` suite: 12 networks and 3 train/test splits that no
exploratory run has seen, at λ = 0, 0.001, 0.1, 0.5, 1 and 2. CMA-ES and L-BFGS get
300,000 evaluations, Adam 1,000,000 steps. Results land in `results/lambda_confirm`:

| file | contents |
|---|---|
| `main_test.csv` | the main test: final test accuracy of CMA-ES vs Adam at λ = 0.5 and 1 |
| `by_lambda.csv` | per λ and optimizer: rates of fitting, generalizing and grokking, accuracies |
| `per_problem.csv` | which optimizers solved which problem |
| `runs.csv` | every run |
| `runs/<optimizer>/curves.csv` | best-so-far curves |

Resubmitting skips the finished optimizers. Use a new `OUT_DIR` whenever you change a
setting; the knobs are in the script's header. To print the report again:

```bash
uv run python scripts/lambda_report.py results/lambda_confirm
```

## One-time setup on the cluster

The job runs in the venv named by `PY` in the script, with gaab installed editable:

```bash
uv pip install --python "$PY" -e .
```
