# Stage 1 datasets and replay memory

| Benchmark | Classes | Tasks x classes | Images and evaluation split |
|---|---:|---|---|
| CIFAR-100 | 100 | 10 x 10 natural or 20 x 5 random | 50,000 train, 10,000 test |
| ImageNet-R, inf_ssm | 200 | 10 x 20 natural | 21,600 train, 2,400 validation, 6,000 test |
| ImageNet-R, mamba_cl | 200 | 20 x 10 shuffled | 24,000 train, 6,000 validation |
| Caltech-256, inf_ssm | 250 selected | 10 x 25 natural | 30,607 in the full collection. Count selected images locally before splitting. |

## Class and image assignments

**Split-CIFAR100.** Natural order assigns labels 0-9 to task 0, then 10-19 and so on.
The default random protocol slices NumPy's `default_rng(seed).permutation(100)` into
groups of five. The position in the group is the local label, starting at zero.
The loader records the random 20-task mapping in `task_split.json` for seed 42
or `task_split_seed<seed>.json` otherwise. Validation aliases test.

**ImageNet-R.** Sort the 200 synset folders as ImageFolder does. For `inf_ssm`,
use one fresh seed-0 torch generator. Draw floor(0.8 N) indices for the development
pool and reserve the rest for test. Draw floor(0.9 pool size) training examples
from that pool with the same generator. The remainder is validation.
For `mamba_cl`, PCG64 seed 2024 shuffles classes only. Image membership comes from
`baselines/mamba-cl/tools/imagenet_r_{train,val}.txt`. Each line is a relative path.
Its folder determines label 0-199. Test aliases validation.

**Caltech-256.** Keep sorted folder indices 0-249 from `256_ObjectCategories`,
excluding the last seven folders including clutter. Apply the same two seed-0
image draws as ImageNet-R inf_ssm to the retained population. Task t covers
[25t, 25(t+1)). The audit reports selected and total counts separately.

## Preprocessing

- `cifar` uses a padded 32-pixel crop (padding 4) and horizontal flip during
  training. Evaluation retains native size. Default channel means are
  (0.5071, 0.4867, 0.4408) and standard deviations (0.2675, 0.2565, 0.2761).
  The ImageNet option uses (0.485, 0.456, 0.406) and (0.229, 0.224, 0.225).
- `inf_ssm` trains with timm's 224-pixel resized crop, flip, RandAugment
  (rand-m9-mstd0.5-inc1), jitter setting 0.3, pixel erasing probability 0.25
  and ImageNet normalization. Evaluation resizes the short side to 256
  (bicubic), center crops 224 and uses CIFAR statistics for CIFAR and
  ImageNet statistics otherwise.
- The ImageNet-R `mamba_cl` approximation uses a bicubic random resized crop
  to 224 and flip, then the same 256-to-224 evaluation geometry. Both use
  ImageNet normalization.


## Replay storage

StatsBuffer stores a mean and population variance per task (2d scalars).
SWRGenerator learns a shared task-conditioned VAE. Count its parameters once
and add the buffer for combined replay cost. LowRankStats instead fits one
rank-16 PPCA trace per class, retaining class-specific centers and correlations.

| Float32 payload per class | Values at d = 384, k = 16 |
|---|---:|
| Mean and residual diagonal | 768 |
| Eigenvectors | 6,144 |
| Eigenvalues | 16 |
| Total | 6,928 |

Thus 4(2d + dk + k) = 27,712 bytes (27.7 decimal KB) versus 100 raw features
at 4 x 100 x 384 = 153,600 bytes, a 5.54-fold reduction in logical payload.
The JSON scaling sweep assumes ten classes per task and 100 examples per class.
`ppca_backing` includes storage retained by tensor views, which can exceed
`ppca` substantially. Neither measure includes Python objects or optimizer state.

## Reproduction and leakage checks

Run with torch, torchvision, NumPy and timm installed from the repository root.

```sh
python scripts/audit_datasets_and_traces.py --synthetic --seed 42 --out-json audit.json --out-md audit.md
python scripts/audit_datasets_and_traces.py --data-root data
```

The second command expects cifar100/cifar-100-python, imagenet-r and
256_ObjectCategories under the data root. Synthetic mode uses label fixtures,
temporary folder entries and the checked-in manifests. It does not decode images.

- Record the revision, package versions, class seed, image seed and transform mode.
- Verify complete class coverage, disjoint tasks and matching train/eval label maps.
- Check path intersections and hash real files for duplicate content across splits.
  The CLI checks membership, not duplicate content or image integrity.
- Fit traces, generators and normalization estimates on training samples only.
  Keep held-out aliases out of model selection. Save exact split indices.
- Inspect JSON fidelity metrics on the balanced two-cluster fixture after 100 CVAE
  updates. Mean L2 measures centroid displacement. Variance ratio divides summed
  generated population variance by the source total. Targets are zero and one.
  PASS requires finite metrics and positive variance. These moments alone cannot
  establish preservation of separate clusters.

## Reading the audit report

Compare runs with matching mode, seed and package versions. Markdown rounds
the replay metrics to five decimal places. JSON preserves the full precision
and includes per-class manifest counts and the memory sweep.

| Check | What to investigate |
|---|---|
| Saved CIFAR split | SKIP means the selected seed has no saved mapping. FAIL means the file cannot be read or its task labels differ from the seeded permutation. Check the root and seed before reusing a mapping. |
| Mamba-CL | Expect 24,000 unique training paths and 6,000 unique validation paths. Local mode also requires every ImageFolder image to appear in exactly one list. Check for stray images or an incomplete extraction. |
| CVAE checkpoint | A fresh two-task model must reproduce both seeded sample batches after a state-dictionary round trip in memory. This check never opens experiment checkpoints. |

Synthetic mode writes its CIFAR mapping only inside a temporary directory.
Local mode reads existing mappings without replacing them. A skipped mapping
does not fail the command. Any failed check produces a nonzero exit code.

## Interpreting replay and split diagnostics

The radius ratio measures how far generated samples lie from the nearest
source cluster. Compute the Euclidean distance to each of the two original
class means, retain the smaller distance for each point and average. Divide
the generated average by the source average. A value above one indicates
greater dispersion around the original centers. A value near one can still
hide a missing cluster, so review mean L2 and variance ratio alongside it.

Read the Markdown memory table by row. Each row adds ten classes and one
task. Buffer + CVAE includes the shared generator once. For PPCA, compare
payload for compact storage and backing bytes for retained tensor storage.
The covariance check separately verifies marginal variances at rank 16 and
the complete covariance at full rank on a correlated 24-dimensional fixture.

The ImageNet-R label check uses sample IDs to expose incorrect split filtering
or class remapping. The 257-image rounding fixture should yield 184 training,
21 validation and 52 test images. These fixtures also run in local mode.

Choose an unsigned 64-bit seed and distinct Markdown and JSON filenames in
existing directories. Existing report files are replaced on a successful
export. Argument errors exit with code 2 before any report is written.

## Comparing dataset runs

Compare the train and validation manifest fingerprints separately. These
SHA-256 values cover ordered file text after newline normalization. A change
in line order affects the result even when membership stays the same.
The seed-zero index fingerprint covers the ordered train, validation and test
index arrays encoded as compact JSON with sorted keys. Identical index hashes
only imply the same image assignment when the sorted input paths also match.

The manifest lookup check builds an in-memory file index. The pixel checks use
a constant RGB patch for CIFAR and a seeded non-square image for ImageNet-R.
They exercise preprocessing without reading research images. For Caltech,
the audit compares the combined task indices with every retained image index
to catch omissions and duplicate assignments within a class.

## Projection and replay regression checks

| Fixture | What a failure can reveal |
|---|---|
| Projection geometry | A protected component survives, a free direction changes, or applying the projection twice changes the result. |
| Projector rank | Zero input consumes rank, weak directions survive the 99% cutoff, or new updates displace the first two protected axes after saturation. |
| Projection inputs | Projecting a transposed gradient changes its values in place, loses precision or accepts the wrong feature width. |
| Trace transport | The transformed mean or full-rank covariance differs from directly mapping the samples and adding the specified noise covariance. |
| Trace relocation | Scaling the covariance misses the residual diagonal or alters a second class. |
| PPCA sampling | Drawing samples consumes the global CPU random stream or resetting the supplied generator fails to reproduce the batch. |
| CVAE gradients | A parameter has missing or nonfinite gradients, or an unused task embedding receives an update signal. |

These checks create fresh CPU objects. The backward pass uses a small random
batch without an optimizer step. No checkpoint, training data or experiment
configuration is required. The transport comparison uses full rank to isolate
the affine calculation from approximation error.
