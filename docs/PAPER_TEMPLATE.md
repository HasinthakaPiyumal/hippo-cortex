# Paper Template: Stage 1 Evaluation Results

## Methods

We evaluated continual learning methods on Split-CIFAR-100 with 10 tasks x 10 classes using the toolkit's standard protocol.

### Evaluation Protocol

**Dataset**: Split-CIFAR-100 (natural order)  
**Tasks**: 10, **Classes per task**: 10  
**Seeds**: 3 (0, 10, 100)  
**Protocol**: Class-IL (shared classification head)  

## Results

```latex
% Insert from: python scripts/stage1_stats_report.py --format latex
\begin{table}[h]
\centering
\caption{Continual Learning Metrics}
\begin{tabular}{lrrr}
\toprule
Method & AA & AIA & FM \\
\midrule
Method A & 0.814 ± 0.005 & 0.812 ± 0.004 & 0.019 ± 0.008 \\
Method B & 0.796 ± 0.006 & 0.794 ± 0.005 & 0.034 ± 0.011 \\
\bottomrule
\end{tabular}
\end{table}
```

### Statistical Testing

Paired t-test across 3 seeds (Holm-Bonferroni corrected):
- **AA**: t=7.23, p=0.0013, d_z=4.18, CI=[0.015, 0.022]
- **FM**: t=-3.45, p=0.0219, d_z=-1.99, CI=[-0.0025, -0.0002]

**Result**: Method A significantly outperforms Method B on accuracy (p=0.0013) with moderate effect size.

## Reproducibility

- Seed set: [0, 10, 100]
- Validation split: 10% held-out (45K train, 5K val, 10K test)
- Code: `python scripts/stage1_stats_report.py --input results/*.json`
- Full reports: See appendix or supplementary materials

## Figures

### Accuracy Curves
```
Insert: python scripts/plot_continual_learning_curves.py --format pdf
```

### Result Matrices
```
Heatmaps per method in supplementary materials
```
