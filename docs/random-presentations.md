# Random graded presentations over F2

`<grlina/random_presentation.hpp>` generates a presentation in any positive
number of parameters. A "random module" here means the cokernel of the sampled
graded presentation. This is a distribution on presentations, not a uniform
distribution on module isomorphism classes.

For `g` generators and `r` relations, first choose a binary `g` by `r` matrix A:

- `bernoulli`: all entries are independent Bernoulli(p). At p=1/2 this is the
  uniform distribution on binary matrices (each of the 2^(g*r) matrices has
  equal probability).
- `graded-bernoulli`: specify the expected density q **after** grading. The raw
  entries are independent Bernoulli(q * 2^d), giving E[nnz(B)] = q*g*r in every
  dimension d. Require 0 <= q <= 2^(-d); infeasible requests are rejected rather
  than capped. A sparse choice q=c/g gives E[nnz(B)]=c*r, independent of d;
  e.g. c=2 matches the two entries per relation in an H0 edge presentation.
  Unlike a fixed q, this remains linear in r as g grows. Actual counts fluctuate,
  and the degree constraints and
  correlations still depend on d.
- `fixed-column-weight`: independently choose a uniformly random k-subset of
  the g rows in each column and put ones at those locations. The specified
  weight is the weight **before** imposing the grading.

These are established finite-field matrix ensembles; see
[Maples, *Singularity of Random Matrices over Finite Fields*](https://arxiv.org/abs/1012.2372)
for independent entries and
[Cooper, Frieze and Pegden, *On the rank of a random binary matrix*](https://arxiv.org/abs/1806.04988)
for independent fixed-weight columns.

Independently assign each generator i a degree a_i and each relation j a
degree b_j, with all coordinates uniform on [0,1]. Define

```text
B_ij = A_ij  if a_i <= b_j in every coordinate,
B_ij = 0     otherwise.
X = coker(B : direct_sum_j free(b_j) -> direct_sum_i free(a_i)).
```

In the multigraded monoid-ring interpretation, a surviving coefficient is multiplied
by the unique monomial of degree b_j-a_i. Thus B is a homogeneous presentation
map and defines a d-parameter persistence module. No chain-complex condition
on a second differential is needed for a presentation.

For Bernoulli(p), an entry survives with unconditional probability p/2^d.
Conditional on the sampled degrees, allowed entries are independent
Bernoulli(p); entries are not generally independent after averaging over the
shared random degrees. The masked fixed-weight model has column weight at
most k. Empty columns, redundant relations and unused generators are kept;
resampling them would give a different model. Distinct degrees do not imply
that a presentation is minimal.

The implementation uses `std::mt19937_64`, separate seeded streams for matrix
and degree draws, and 53-bit uniform coordinates in [0,1). This approximates
the continuous law; the missing endpoint has zero probability in that law.
Exact coordinate collisions are resampled on each axis across all generator
and relation degrees. Each axis therefore has distinct sampled coordinates.
The finite per-axis draws are consequently uniform without replacement from
the 53-bit grid. The independent continuous law describes the ideal model;
the seeded implementation supplies reproducible pseudorandom approximations.
Seeds reproduce a presentation on the same implementation; standard-library
`std::sample` sequences for fixed-weight columns need not agree across C++
libraries. Archive the SCC and its hash for portable reproducibility.

With the same seed and g/r counts, two- and three-parameter samples share the
entry uniform draws and their first two coordinate axes. For the raw Bernoulli
model with equal p, they share the same base matrix and 3D adds one constraint.
For `graded-bernoulli`, the thresholds q*2^d differ, so the binary matrices are
not identical or nested. This is a paired comparison, not two independent
samples. Sampling matrix entries on demand before testing
the degree constraint has the same law as constructing A first and masking it.

## Generate SCC files

```sh
cmake -S . -B build
cmake --build build --target random_module random_presentation_test -j 2
ctest --test-dir build -R '^random_presentation_test$' --output-on-failure

# PARAMETERS GENERATORS RELATIONS MODEL P_OR_DENSITY_OR_K SEED OUTPUT
./build/random_module 3 640 640 bernoulli 0.5 42 random_3d.scc
./build/random_module 2 640 640 fixed-column-weight 8 42 random_sparse_2d.scc
# Sparse expected count 2*r=440, matching the 160-point Gaussian-cluster H0 input:
# q=2/g=2/160=0.0125; raw p is 0.05 in 2D and 0.1 in 3D.
./build/random_module 2 160 220 graded-bernoulli 0.0125 42 matched_2d.scc
./build/random_module 3 160 220 graded-bernoulli 0.0125 42 matched_3d.scc
```

The CLI supports any positive parameter count. It prints counts of nonzero
entries and empty columns and writes an SCC presentation with 17-digit degree
precision. It does not minimize the presentation.

## Use the C++ API

```cpp
#include <grlina/graded_linalg.hpp>

graded_linalg::RandomPresentationOptions options;
options.seed = 42;
options.probability = 0.5;
auto sampled = graded_linalg::random_presentation(3, 640, 640, options);
auto matrix = sampled.matrix<3>();
graded_linalg::Module<decltype(matrix)> X(std::move(matrix));
```

Select `RandomMatrixModel::fixed_column_weight` and set `column_weight` to
change ensembles. Select `RandomMatrixModel::graded_bernoulli` and set `density`
to control expected retained density independently of d.
`random_presentation` returns the degrees and sparse columns
before any sorting or minimization. `matrix<d>()` constructs a native coordinate
matrix; `to_stream(out)` serializes the runtime-dimensional sample directly.
