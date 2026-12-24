# Architecture Decisions

## Why Lower-Triangular Matrices?

Efficiency: O(T²/2) space instead of O(T²)
Clarity: Prevents invalid upper entries
Standard: Matches continual learning literature

## Why Separate Scripts?

Modularity: Each tool does one thing well
Composability: Chain tools in pipelines
Testability: Each script has unit tests
Flexibility: Users pick what they need

## Why JSON+CSV Support?

JSON: Structured, metadata-friendly
CSV: Lightweight, universally readable
Auto-detection: Works transparently

## Why CPU-Only?

GPU inference unnecessary: Pure statistics
Accessibility: Runs on any laptop
Determinism: No CUDA version issues
