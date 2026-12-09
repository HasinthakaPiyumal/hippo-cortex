# Statistical Testing Guide

## When to Use Which Test

| Scenario | Test | Requirement |
|----------|------|-------------|
| Compare 2 methods | Paired t-test | n ≥ 2 seeds |
| Compare 3+ methods | ANOVA | n ≥ 2 per method |
| Non-normal data | Mann-Whitney | n ≥ 10 |
| Within-method variation | Confidence interval | n ≥ 1 |

## Assumptions

1. Independence: seeds don't influence each other
2. Normality: differences approximately normal (n ≥ 3 assumed sufficient)
3. Equal variance: optional with Welch correction
