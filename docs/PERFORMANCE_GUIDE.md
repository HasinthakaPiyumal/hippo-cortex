# Performance & Scalability Guide

## Running Large Evaluations

### Memory Management
- Load matrices one at a time for 100+ tasks
- Use streaming computation for aggregation
- Delete intermediate results after processing

### Speed Optimization
- Validation: ~100ms per matrix
- Statistics: ~10ms per seed
- Plotting: ~5s per method with matplotlib

### Benchmarks
- 10 tasks × 10 seeds: ~1 second
- 100 tasks × 10 seeds: ~5 seconds
- 20 methods × 3 seeds each: ~10 seconds full pipeline

## Parallel Processing

Use GNU parallel or xargs:
```bash
ls results/*.json | parallel python scripts/validate_results.py --input {}
```

## Remote Execution

SLURM:
```bash
sbatch --array=0-9 --cpus-per-task=4 scripts/batch_evaluate.py
```

Docker:
```bash
docker run -v results:/data hippo-eval --input /data/*.json --output /data/reports/
```
