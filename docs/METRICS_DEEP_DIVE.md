# Deep Dive: Continual Learning Metrics

## Why Each Metric Matters

### AA (Average Accuracy)
- Snapshot at task k
- Answers: "How well does the model perform right now?"
- Use: Monitor learning progress

### AIA (Average Incremental Accuracy)
- Mean of AA across all steps
- Answers: "How smooth was the learning?"
- Use: Penalize early struggles

### FM (Forgetting Measure)
- Peak to final drop on old tasks
- Answers: "How much did the model forget?"
- Use: Measure catastrophic forgetting

### BWT (Backward Transfer)
- Impact of new learning on old tasks
- Answers: "Did learning new tasks help or hurt old ones?"
- Use: Detect positive/negative transfer

## Common Misconceptions

1. **Higher AA is always better** - True, but check AIA too
2. **FM=0 means no forgetting** - Only for old tasks, not new
3. **BWT=0 means no interaction** - Possible with isolation, unusual with shared features
