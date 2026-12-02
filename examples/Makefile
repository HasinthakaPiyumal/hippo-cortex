.PHONY: demo validate report plot compare export clean help all

help:
	@echo "Stage 1 Evaluation Toolkit — Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  demo      Run offline demo with synthetic data"
	@echo "  validate  Validate result matrices"
	@echo "  report    Generate statistical reports"
	@echo "  plot      Create visualization plots"
	@echo "  compare   Compare methods side-by-side"
	@echo "  export    Export to W&B"
	@echo "  all       Run validate, report, plot, compare"
	@echo "  clean     Remove generated files"
	@echo ""
	@echo "Example:"
	@echo "  make demo              # Offline demo"
	@echo "  make validate INPUT=results/ VERBOSE=1"
	@echo "  make all INPUT=results/ OUT=reports/"

# Variables
INPUT ?= results/
OUT ?= reports/
PLOTS ?= plots/
COMPARE ?= comparison/
VERBOSE ?= 0

demo:
	python scripts/stage1_stats_report.py --demo --format all --out-dir $(OUT)
	@echo "[OK] Demo complete. Check $(OUT)/"

validate:
	python scripts/validate_results.py --input '$(INPUT)*.json' \
		$(shell [ "$(VERBOSE)" = "1" ] && echo "--verbose" || echo "")
	@echo "[OK] Validation complete"

report:
	mkdir -p $(OUT)
	python scripts/stage1_stats_report.py \
		--input '$(INPUT)*.json' \
		--out-dir $(OUT) \
		--format all
	@echo "[OK] Reports written to $(OUT)"

plot:
	mkdir -p $(PLOTS)
	python scripts/plot_continual_learning_curves.py \
		--input '$(INPUT)*.json' \
		--out-dir $(PLOTS) \
		--format png
	@echo "[OK] Plots written to $(PLOTS)"

compare:
	mkdir -p $(COMPARE)
	python scripts/compare_methods.py \
		--method mamba_cl '$(INPUT)mamba_cl_*.json' \
		--method inf_ssm '$(INPUT)inf_ssm_*.json' \
		--out-dir $(COMPARE) \
		--format md
	@echo "[OK] Comparison written to $(COMPARE)"

export:
	python scripts/export_to_wandb.py \
		--input '$(INPUT)*.json' \
		--project hippocortex-stage1
	@echo "[OK] Exported to W&B"

all: validate report plot compare
	@echo "[OK] Full pipeline complete"

example:
	python examples/stage1_eval_example.py
	@echo "[OK] Example complete"

clean:
	rm -rf $(OUT) $(PLOTS) $(COMPARE)
	@echo "[OK] Cleaned generated files"
