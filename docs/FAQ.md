# Frequently Asked Questions

## General

**Q: What's the difference between AA and AIA?**  
A: AA is the average accuracy after each task (snapshot). AIA is the average of all AA values across the learning sequence (trajectory). AIA penalizes methods that struggle early.

**Q: Why does FM exclude the newest task?**  
A: The newest task hasn't been trained yet, so including R[k,k] would conflate new learning with old-task retention. FM measures forgetting of OLD tasks only.

**Q: Can I use percentages (0–100) instead of fractions (0–1)?**  
A: The toolkit auto-detects and converts with a warning. Best practice: use fractions consistently.

## Results & Validation

**Q: What's a "lower-triangular matrix"?**  
A: Entry R[i,j] is valid only when j ≤ i (task j learned up to or during task i). Upper entries are NaN.

```
    j=0   j=1   j=2
i=0 [0.90  nan   nan ]  ← Lower triangle
i=1 [0.80  0.70  nan ]     (j <= i)
i=2 [0.60  0.65  0.85]
```

**Q: I have only 1 seed. Can I still use the toolkit?**  
A: Yes, but no statistical test (requires n ≥ 2). Report as pilot/exploratory. Collect 3+ seeds for validation.

**Q: My accuracies don't decrease over time (no forgetting). Is that bad?**  
A: Depends on your method. If using memory replay or parameter isolation, no forgetting is expected. If using EWC or simple finetuning, low forgetting is surprisingly good.

## Statistical Testing

**Q: What p-value threshold should I use?**  
A: Convention is α=0.05 (5% false positive rate). Adjust if needed. For exploratory work, α=0.10 is common.

**Q: What's the difference between Holm-Bonferroni and Benjamini-Hochberg?**  
A: 
- **Holm-Bonferroni**: Very conservative, controls family-wise error rate
- **Benjamini-Hochberg**: Less conservative, controls false discovery rate (FDR)

Use Holm for ≤5 comparisons, BH for many comparisons.

**Q: I have 2 seeds. Can I run a t-test?**  
A: Technically yes, but power is very low (~30%). Better to collect a 3rd seed.

**Q: What's Cohen's d_z?**  
A: Effect size for paired differences. Interpretation:
- |d_z| < 0.2: Small
- 0.2–0.5: Small-to-medium
- 0.5–0.8: Medium
- > 0.8: Large

**Q: What's the 95% confidence interval?**  
A: Range where the true mean difference likely falls (with 95% confidence). Narrow CI = precise estimate, wide = uncertain.

## Evaluation Protocol

**Q: Class-IL vs Task-IL — which should I use?**  
A: Both, if possible. Class-IL is more realistic (no task ID at test). Task-IL shows upper bound (oracle task ID). Report separately.

**Q: What's "fair variant selection"?**  
A: Use only training data (minus 10% held-out validation) for hyperparameter tuning. Never touch test data.

**Q: Can I validate on the test set?**  
A: **No.** This is data leakage. Reserve 10% of training data as held-out validation instead.

**Q: How should I split CIFAR-100 across tasks?**  
A: Conventionally, natural order (0–9 → task 0, 10–19 → task 1, etc.) or random permutation. Document your choice.

## Export & Reporting

**Q: What format should I use for publication?**  
A: LaTeX (for papers), CSV (for sharing), JSON (for code/tools).

**Q: How do I export to W&B?**  
A: Use `python scripts/export_to_wandb.py --input results/*.json`.

**Q: Can I generate plots for my paper?**  
A: Yes, with `python scripts/plot_continual_learning_curves.py`. Output is PNG/PDF.

**Q: How do I cite the toolkit?**  
A: Include the commit hash and reference docs/eval-protocol.md.

## Troubleshooting

**Q: "accuracy=X appears to be percentage" warning**  
A: Input is 95.5 not 0.955. Toolkit auto-converts but check the output is correct.

**Q: "Entry [i][j] not set" error**  
A: Matrix is incomplete or in wrong order. Ensure R[i,j] is set for all j ≤ i.

**Q: "sample_std is zero" warning**  
A: Only 1 seed or all seeds have identical values. Need variance to run t-test.

**Q: "No input files" error**  
A: Use `--input results/*.json` or `--demo` for offline testing.

**Q: matplotlib/scipy not found**  
A: Optional dependencies. Install with `pip install matplotlib scipy` if needed. CLI tools work without them.

**Q: Can I run this offline?**  
A: Yes! Use `python scripts/stage1_stats_report.py --demo`. No data, W&B, or internet required.

## Workflow

**Q: What's the recommended evaluation workflow?**  
A:
1. Validate matrices: `python scripts/validate_results.py --input results/*.json`
2. Generate stats: `python scripts/stage1_stats_report.py --input results/*.json --format all`
3. Create plots: `python scripts/plot_continual_learning_curves.py --input results/*.json`
4. Compare methods: `python scripts/compare_methods.py --method A results/a*.json --method B results/b*.json`

**Q: Can I automate this?**  
A: Yes, see `docs/BEST_PRACTICES.md` for a Makefile example.

**Q: How long does evaluation take?**  
A: Usually < 1 second for 100-task matrices with 10 seeds. Plotting is slower (~5–10 seconds).

## Advanced

**Q: Can I use custom statistical tests?**  
A: Toolkit provides t-test, Cohen's d_z, Holm-Bonferroni, BH. For other tests, export CSV and use external tools (R, scipy, etc.).

**Q: Can I modify the metrics?**  
A: Sure! See `scripts/stage1_stats_report.py` for formulas. Create a custom script based on the reference implementation.

**Q: Can I run on GPU?**  
A: Not needed. Toolkit is CPU-only and uses pure NumPy. Runs on any machine in seconds.

**Q: How do I reproducibly archive results?**  
A: 1. Commit result JSONs to git
2. Record git commit hash
3. Log W&B run ID
4. Export git-committed reproducible plot metadata

---

**Still have questions?** Open an issue or see `docs/EVALUATION_TOOLKIT.md` for detailed reference.
