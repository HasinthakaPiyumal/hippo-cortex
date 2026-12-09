# Real-World Scenario: Publishing Stage 1 Results

## Workflow

1. **Train 3 seeds** of your method (seed 0, 10, 100)
2. **Export result matrices** to JSON
3. **Run validation**: `python scripts/validate_results.py --input results/*.json --verbose`
4. **Generate stats**: `python scripts/stage1_stats_report.py --input results/*.json --format all`
5. **Create plots**: `python scripts/plot_continual_learning_curves.py --input results/*.json`
6. **Compare with baselines**: `python scripts/compare_methods.py --method Your_Method results/your_*.json --method Baseline results/baseline_*.json`

## Output Files

- `reports/stats_report.md` - For discussion
- `reports/stats_report.tex` - For paper
- `plots/accuracy_curves.png` - For figures
- `comparison.md` - For related work

## Publication Checklist

- [ ] 3+ seeds (5+ preferred)
- [ ] 10% validation split used
- [ ] No test-set leakage
- [ ] Paired t-test run (Holm-Bonferroni corrected)
- [ ] Effect size (Cohen's d_z) reported
- [ ] 95% CI on differences reported
- [ ] Result matrix included (supplementary)
- [ ] Seed set documented
- [ ] W&B run IDs logged
