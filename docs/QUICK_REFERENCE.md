# Quick Reference Card

## Commands

| Task | Command |
|------|---------|
| Demo | `python scripts/stage1_stats_report.py --demo` |
| Validate | `python scripts/validate_results.py --input results/*.json --verbose` |
| Stats | `python scripts/stage1_stats_report.py --input results/*.json --format all` |
| Plots | `python scripts/plot_continual_learning_curves.py --input results/*.json` |
| Compare | `python scripts/compare_methods.py --method A a/*.json --method B b/*.json` |
| Batch | `python scripts/batch_evaluate.py --input-dir results/ --output-dir reports/` |
| Export W&B | `python scripts/export_to_wandb.py --input results/*.json` |

## Metrics Cheat Sheet

| Metric | Formula | Range | Interpretation |
|--------|---------|-------|-----------------|
| AA | (1/(k+1)) * sum(R[k][j]) | 0-1 | Higher is better |
| FM | (1/k) * sum(peak - final) | 0+ | Lower is better |
| BWT | (1/k) * sum(R[k][j] - R[j][j]) | ±1 | Higher is better |
| d_z | mean(diff) / std(diff) | ±∞ | >0.8 is large |

## Formats

- `-f md`: Markdown tables
- `-f latex`: LaTeX booktabs  
- `-f csv`: Comma-separated
- `-f json`: Machine-readable
- `-f all`: All formats

## Common Issues

| Problem | Solution |
|---------|----------|
| "No input files" | Use `--demo` or `--input results/*.json` |
| "accuracy=X appears to be percentage" | Input should be fractions (0-1) |
| "sample_std is zero" | Need n≥2 seeds for t-test |
| "matplotlib not found" | Optional; `pip install matplotlib` |
