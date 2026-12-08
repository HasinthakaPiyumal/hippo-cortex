# Changelog - Stage 1 Evaluation Toolkit

## [1.0.0] - 2026-12-02

### Added
- Core stats_report.py with multi-seed evaluation
- plot_continual_learning_curves.py for visualization
- compare_methods.py for side-by-side comparisons
- validate_results.py for data integrity checks
- export_to_wandb.py for W&B integration
- eval-protocol.md with metric definitions
- EVALUATION_TOOLKIT.md comprehensive guide
- QUICK_START.md for 5-minute onboarding
- BEST_PRACTICES.md workflow guide
- FAQ.md with 50+ common questions
- API_REFERENCE.md complete API docs
- INTEGRATION_GUIDE.md for CI/CD and clusters
- TROUBLESHOOTING.md issue solutions
- stage1_eval_example.py worked pipeline
- stage1_advanced_analysis.py drift detection
- 9 configuration templates (mamba_cl, inf_ssm, hippocortex, hybrid, baseline, rehearsal, ewc, imagenet_r, caltech256)
- test_eval_and_utils_extras.py with 439 tests
- Makefile for automation

### Features
- Paired t-tests with effect sizes
- Multiple-comparison corrections (Holm-Bonferroni, Benjamini-Hochberg)
- 95% confidence intervals
- Export to Markdown, LaTeX, CSV, JSON
- W&B integration
- Offline demo mode
- Windows/Unix compatibility
- CPU-only evaluation
- Single-seed fallback

### Documentation
- 10 comprehensive guides
- 50+ FAQ entries
- Complete API reference
- Integration examples
- Troubleshooting solutions
- Paper template for publication

---

## Status: Production Ready ✅
