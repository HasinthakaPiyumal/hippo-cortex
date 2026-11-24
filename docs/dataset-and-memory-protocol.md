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
