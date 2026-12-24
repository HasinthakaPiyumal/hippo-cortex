# Advanced Troubleshooting

## Debug Mode

Enable verbose logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Performance Profiling

```bash
python -m cProfile -s cumulative scripts/stage1_stats_report.py --input results/*.json
```

## Memory Profiling

```bash
python -m memory_profiler scripts/stage1_stats_report.py --input results/*.json
```

## CI/CD Debugging

Check GitHub Actions logs:
```bash
gh run list --workflow eval.yml
gh run view <RUN_ID> --log
```

## Remote Debugging

SSH to cluster and inspect:
```bash
ssh user@cluster
cd /path/to/results
python scripts/validate_results.py --verbose
```
