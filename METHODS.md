# What changed in the comparison?

## Panel and predictions

We used [Geo-FNO Elasticity](https://jmlr.org/papers/volume24/23-0064/23-0064.pdf#page=14). The [public evaluation code](https://github.com/thuml/Transolver/blob/75e0f67643806a81cd1d3f6adc88dd8c02416fe7/PDE-Solving-StandardBenchmark/exp_elas.py) uses the first 1,000 cases for fitting and the last 200 for testing. We sampled 64 distinct cases from indices 1000–1799 with NumPy PCG64 seed 80015, leaving the official test cases untouched. We found no duplicate point clouds within this sample or against the training set. Prior exposure by others is possible.

Before evaluating these cases we fixed the predictors, criteria and solver settings locally. Predictions were saved before generating either refined solution. The two checkpoints take coordinates only.

- [HiPRL LinearNO](https://github.com/HiPRL/LinearNO/tree/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark) uses learned attention temperatures and a scalar stress output.
- [Efradeca equilibrium LinearNO](https://huggingface.co/Efradeca/transolver-linearno-elasticity/tree/6c9249b6df49641ceb3641b90c4c3595f05deafb) uses a shared query/key projection and a three-channel stress head. We compute von Mises stress as in the released inference code. Its model card describes the shipped weights as the best of three runs on the public test set.

Training histories and budgets differ. This comparison concerns these two sets of weights. It cannot isolate the effect of an architecture or training method.

## Numerical target

We inferred a discrete calculation consistent with the archived stress. Each group of nine sites is treated as a tensor-product Gauss rule on a curved biquadratic element, giving 108 elements. We reconstructed the maps, clamped the bottom edge, loaded the top with vertical traction 100 and left the other boundaries free. The same domain and original observation points were used throughout.

The calculation uses the small-strain convention and the plus sign in the second material term, motivated by the [element](https://github.com/kailaix/NNFEM.jl/blob/044bd1ed9c6742cca2161f4c750716342def2efc/src/elements/SmallStrainContinuum.jl) and [material code](https://github.com/kailaix/NNFEM.jl/blob/044bd1ed9c6742cca2161f4c750716342def2efc/src/materials/PlaneStressIncompressibleRivlinSaunders.jl). The constants are 186300 and 9790. [The implemented law](replay/graded.py) reproduces the stored scalar stresses under coarse Q2 discretization with maximum case error below 1.2 × 10⁻¹¹. This agreement does not identify a unique generator or validate the law experimentally.

Two implementations split each parent into 5 × 5 children with fourth-degree elements. The primary solver uses cosine grading, equispaced nodes, six Gauss points per axis and a reused initial tangent. The second uses uniform spacing, Lobatto nodes, five Gauss points per axis and fresh Newton tangents. The largest disagreement was 2.54% **of the original-to-refined shift**. Using 7 × 7 children in the graded solver on the first eight cases changed the result by at most 0.41% of that shift. We required each ratio below 10%, valid solves, coarse replay below 10⁻⁷ and a lower confidence bound above 1% on the mean shift.

Mean shift relative to archived stress was **3.219%** (paired case bootstrap 95% interval 3.047–3.401%). The two implementations share the assumed domain, mechanics and SciPy linear algebra. These checks support numerical agreement only.

## Effect size and uncertainty

Each score is the mean over cases of the Euclidean prediction error divided by the norm of that case's reference. For this pair the relative advantage is the difference of the mean errors divided by the larger mean. Gaps below are Efradeca minus HiPRL, in percentage points.

| Reference | Gap | Adjusted interval | Adjusted interval for decrease in absolute gap |
| --- | ---: | ---: | ---: |
| Archive | 0.12663 | [0.10117, 0.15650] | — |
| Graded | 0.01530 | [−0.01003, 0.05031] | [0.07358, 0.14649] |
| Uniform | 0.01558 | [−0.00996, 0.05097] | [0.07311, 0.14638] |

We drew 20,000 paired bootstrap samples of 64 geometries with PCG64 seed 80016. Each contrast uses percentile endpoints 0.025/15 and 1 − 0.025/15 to adjust for the 15 predictor pairs. The two reference calculations are sensitivity checks on the same cases. Intervals describe case sampling only. Weighting by physical area also reduced the gap, from 0.12127 to 0.01822 percentage points on the graded solver.

**Why the gap can narrow.** Write the original prediction error vector as *e* and the change in labels as *d*, both divided by the original label norm. The new squared distance on that scale is ‖e‖² + ‖d‖² − 2⟨e,d⟩. Even setting both models' inner products to zero would reduce the mean distance gap from 0.12663 to 0.02796 percentage points. The actual gap on this scale is 0.01530. This geometric diagnostic illustrates how a common offset can hide a difference. It gives no causal attribution.

## Selection and scope

The screen contained six fixed predictors. The CSV also records an XY kernel regressor, a POD branch, a shared point decoder and a diagnostic Transolver++ reconstruction. The first three used canonicalized mesh features and had archived mean errors of 6.71%, 3.96% and 6.28%. We used three seeds each for the two local neural models and averaged their case errors. The last reconstruction lacked an exact source and split match, so it was ineligible for a claim. Its small change in mean ordering is inconclusive.

We required both archived errors at most 2.5%, an adjusted interval excluding zero, a gap of at least 0.10 percentage points and a relative advantage of at least 15%. A qualifying change required either a supported reversal of at least 0.05 percentage points or a reduction to at most half the absolute gap and one quarter the relative gap, with the adjusted interval for the reduction above zero. We checked both references, area weighting and direction across available seeds. The focal pair alone qualified, by narrowing. No supported reversal emerged.

## Reproduce

1. **Check the numbers** with `python3 audit.py`. [scores.csv](scores.csv) contains all individual error ratios. [references.csv](references.csv) contains relative field shifts, refined-to-archive norm ratios, coarse replay errors and refinement checks. All case IDs are zero-based. The first eight cases have an extra sensitivity solve. The separate scoring check matched all 336 checked means, contrasts and interval endpoints to floating-point precision.
2. **Rebuild the focal comparison** with Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.15.0 (versions used here). Put these four original files in a directory of your choice. The replay verifies their SHA-256 digests before loading.
   - [Elasticity arrays](https://drive.google.com/drive/folders/1YBuaoTdOSr_qzaow-G-iwvbUI7fiUzu8) — `Random_UnitCell_XY_10.npy` and `Random_UnitCell_sigma_10.npy`
   - [HiPRL weights](https://drive.google.com/file/d/1C8pqtT9H1CgQgt0hIMOM1JUa_Ofd2335/view) — `elas_LinearAttnNeuralOperator.pt`
   - [Efradeca weights](https://huggingface.co/Efradeca/transolver-linearno-elasticity/blob/6c9249b6df49641ceb3641b90c4c3595f05deafb/model.safetensors) — `model.safetensors`

```sh
python3 replay/run.py /path/to/inputs --workers 2
```

The CPU replay took about two minutes with six workers on one workstation. It uses the known archive layout for both solves. The original uniform calculation also recovered cell groups from shuffled coordinates. The script compares both solvers and both checkpoints with the recorded per-case errors, allowing small floating-point variation. The other four screening predictors are supplied as scores only. No weights or benchmark fields are redistributed.
