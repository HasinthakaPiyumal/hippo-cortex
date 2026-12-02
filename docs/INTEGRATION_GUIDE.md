# Integration Guide

Integrating the evaluation toolkit into your workflow.

## Existing Experiments

### Mamba-CL Integration
Your training loop outputs per-task accuracies. Collect into ResultMatrix:

```python
# In your training script
from scripts.stage1_stats_report import ResultMatrix

R = ResultMatrix(num_tasks=20)
for train_task in range(20):
    # ... train on task train_task ...
    for test_task in range(train_task + 1):
        acc = evaluate_on_task(test_task)
        R.update(train_task, test_task, acc)

# Save at the end
import json
result = {
    "matrix": R.as_list(),
    "metadata": {
        "method": "mamba_cl",
        "seed": args.seed,
        "num_tasks": 20,
    }
}
with open(f"results/mamba_cl_seed{args.seed}.json", "w") as f:
    json.dump(result, f, indent=2)
```

### inf-SSM Integration
Similarly for inf-SSM:

```python
from scripts.stage1_stats_report import ResultMatrix

R = ResultMatrix(num_tasks=10)
for t in range(10):
    # Train on task t
    # Evaluate on tasks 0..t
    for j in range(t + 1):
        # Shared-head or per-task-head evaluation
        acc = model.evaluate(task_j_test_set, head="shared")
        R.update(t, j, acc)

# Export
export_dict = {
    "matrix": R.as_list(),
    "metadata": {...},
    "memory": {
        "peak_gpu_mb": tracker.peak_gpu_mb,
        "peak_cpu_rss_mb": tracker.peak_cpu_rss_mb,
        "swr_buffer_mb": buffer.memory_bytes() / (1024**2),
    }
}
save_json(export_dict, f"results/inf_ssm_seed{seed}.json")
```

## W&B Logging

Log metrics alongside results:

```python
import wandb

# During training
for train_task in range(num_tasks):
    wandb.log({"task": train_task})
    for test_task in range(train_task + 1):
        acc = evaluate_on_task(test_task)
        wandb.log({
            f"test/task_{test_task}_acc": acc,
            "train_task": train_task,
        })

# At the end
for i in range(num_tasks):
    wandb.log({
        f"final/AA_task_{i}": compute_aa(...),
        f"final/FM_task_{i}": compute_fm(...),
    })

wandb.finish()
```

## CI/CD Pipeline

### GitHub Actions Example

```yaml
name: Stage 1 Evaluation

on:
  pull_request:
    paths:
      - 'experiments/stage1_split_cifar100/**'
      - 'hippocortex/cl/**'

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.11'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install matplotlib scipy
      
      - name: Validate results
        run: |
          python scripts/validate_results.py \
            --input results/*.json --verbose
      
      - name: Generate reports
        run: |
          python scripts/stage1_stats_report.py \
            --input results/*.json \
            --out-dir reports/ --format all
      
      - name: Upload reports
        uses: actions/upload-artifact@v3
        with:
          name: evaluation-reports
          path: reports/
```

## Notebook Integration

### Jupyter Example

```python
# In Jupyter
from pathlib import Path
import json
from scripts.stage1_stats_report import (
    load_result_matrix, SeedMetrics, aggregate_metrics
)

# Load results
result_dir = Path("results")
all_metrics = {}

for method_dir in result_dir.iterdir():
    if method_dir.is_dir():
        all_metrics[method_dir.name] = []
        for seed_file in method_dir.glob("*_seed*.json"):
            R, _ = load_result_matrix(seed_file)
            sm = SeedMetrics.from_result_matrix(R, seed=0)
            all_metrics[method_dir.name].append(sm)

# Aggregate and display
for method, seed_metrics in all_metrics.items():
    agg = aggregate_metrics(seed_metrics, method)
    print(f"{method}: AA={agg.aa_mean[-1]:.4f} ± {agg.aa_std[-1]:.4f}")
```

## Remote Cluster Integration

### SLURM Job Script

```bash
#!/bin/bash
#SBATCH --job-name=stage1-eval
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00

cd /path/to/hippo-cortex

# Run training (generates result matrices)
python experiments/stage1_split_cifar100/run_finetune.py \
    --seed 0 --out results/

# Wait for other seeds to complete (or manage externally)
wait

# Evaluate all seeds
python scripts/stage1_stats_report.py \
    --input results/*_seed*.json \
    --out-dir reports/ \
    --format all

# Optional: upload to W&B
python scripts/export_to_wandb.py \
    --input results/*_seed*.json \
    --project hippocortex-stage1
```

## Docker Integration

### Dockerfile

```dockerfile
FROM python:3.11

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt && \
    pip install matplotlib scipy

COPY scripts/ /app/scripts/
COPY examples/ /app/examples/
COPY docs/ /app/docs/

ENTRYPOINT ["python", "scripts/stage1_stats_report.py"]
```

Build and run:
```bash
docker build -t hippo-eval .
docker run -v /path/to/results:/data hippo-eval \
    --input /data/*.json --out-dir /data/reports/
```

## Version Control

### .gitignore

```
# Results (temporary, regenerated)
results/
reports/
plots/
comparison/

# Cache
__pycache__/
*.pyc
.pytest_cache/

# W&B
wandb/

# Python
venv/
.venv/
env/

# IDE
.vscode/
.idea/
*.swp
```

### Commit Strategy

```bash
# Commit code and configs only
git add scripts/ examples/config_*.json docs/

# Track results separately (optional)
git add results/mamba_cl_seed*.json  # Only production results
git commit -m "feat(eval): add Stage 1 results for mamba_cl (3 seeds)"

# Or use git-lfs for large matrices
git lfs track "results/*.json"
git add results/
```

## Performance Tuning

### Large Result Sets

For 100+ tasks or 10+ methods:
```python
# Use chunked loading
def load_in_chunks(pattern, chunk_size=10):
    from glob import glob
    files = list(glob(pattern))
    for i in range(0, len(files), chunk_size):
        for f in files[i:i+chunk_size]:
            yield load_result_matrix(f)

# Process iteratively instead of all-at-once
```

### Parallel Processing

```python
# Parallel validation
from multiprocessing import Pool

files = glob("results/*.json")
with Pool() as p:
    results = p.map(validate_single_file, files)
```

## Troubleshooting Integration

### "Module not found" errors

Ensure toolkit is on Python path:
```python
import sys
sys.path.insert(0, '/path/to/hippo-cortex')
from scripts.stage1_stats_report import ...
```

### Memory limits on large matrices

Stream-process instead:
```python
# Don't load all seeds at once
for seed in [0, 10, 100]:
    R, _ = load_result_matrix(f"results/method_seed{seed}.json")
    process_single(R)
    del R  # Free memory
```

### W&B connection issues

Use dry-run mode:
```bash
python scripts/export_to_wandb.py --input results/*.json --dry-run
```

---

**Integration complete!** Your workflow now has:
✓ Automatic result collection  
✓ Statistical validation  
✓ Publication-ready reports  
✓ CI/CD pipeline support  
✓ Remote cluster compatibility  

Happy evaluating! 🚀
