# Quick Start: Stage 1 Evaluation Toolkit

5-minute guide to get running.

## Installation

No new dependencies needed. All tools use libraries already in `requirements.txt`:
```bash
pip install numpy scipy matplotlib pytest
```

## 1. Run the Demo (Offline, No Data)

```bash
cd hippo-cortex
python scripts/stage1_stats_report.py --demo --format all --out-dir results/
```

Output: Markdown, CSV, JSON, LaTeX reports with synthetic data.

## 2. Load Your Results

Prepare JSON files with result matrices:

```json
{
  "matrix": [
    [0.90, null, null],
    [0.80, 0.70, null],
    [0.60, 0.65, 0.85]
  ]
}
```

Name them: `method_seed0.json`, `method_seed10.json`, `method_seed100.json`

## 3. Evaluate & Compare

```bash
# Generate statistical report
python scripts/stage1_stats_report.py \
    --input results/mamba_cl_seed*.json results/inf_ssm_seed*.json \
    --out-dir reports/ --format all

# Compare methods side-by-side
python scripts/compare_methods.py \
    --method mamba_cl results/mamba_cl_seed*.json \
    --method inf_ssm results/inf_ssm_seed*.json \
    --out-dir comparison/ --format md latex

# Plot curves
python scripts/plot_continual_learning_curves.py \
    --input results/*/results_seed*.json \
    --out-dir plots/
```

## 4. Validate Results

```bash
# Check matrix structure and values
python scripts/validate_results.py --input results/*.json --verbose
```

## 5. Try Examples

```bash
# Worked end-to-end pipeline
python examples/stage1_eval_example.py

# See available configs
ls examples/config_*.json
ls examples/stage1_*.py
```

## Common Tasks

### Export to W&B
```bash
python scripts/export_to_wandb.py \
    --input results/*.json \
    --project hippocortex-stage1 \
    --run-name analysis
```

### Generate LaTeX Table for Paper
```bash
python scripts/stage1_stats_report.py \
    --input results/*.json \
    --out-dir paper/ \
    --format latex
```

### Single-Seed Analysis (Pilot)
```bash
python scripts/stage1_stats_report.py \
    --input results/method_seed0.json \
    --out-dir pilot/ \
    --format md
```

## Metric Definitions (30-second version)

| Metric | Meaning | Range |
|--------|---------|-------|
| **AA** | Average accuracy on all tasks | 0–1 (higher=better) |
| **AIA** | Average of AA across all steps | 0–1 (higher=better) |
| **FM** | Forgetting on old tasks | 0+ (lower=better) |
| **BWT** | Backward transfer on old tasks | ±1 (positive=better) |
| **TIL** | Task-IL accuracy (oracle task ID) | 0–1 (higher=better) |

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "accuracy=X appears to be percentage" | Input is 95.5 not 0.955. Auto-corrected, verify output. |
| "Entry [i][j] not set" | Matrix not filled properly. Check update order. |
| "sample_std is zero" | Only 1 seed. Need 3+ for statistical tests. |
| "No input files" | Use `--demo` or `--input results/*.json` |

## Next Steps

- Read [docs/eval-protocol.md](eval-protocol.md) for detailed metric definitions
- Read [docs/EVALUATION_TOOLKIT.md](EVALUATION_TOOLKIT.md) for full API reference
- Check [examples/](../examples/) for more scenarios
- Run `python scripts/stage1_stats_report.py --help` for all CLI options

---

**That's it!** You now have:
✓ Multi-seed evaluation  
✓ Statistical testing  
✓ Publication-ready exports  
✓ Online & offline modes  

Happy evaluating! 📊
