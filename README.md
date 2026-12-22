# NLPModelsExtensions.jl

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/madsuite-org/NLPModelsExtensions.jl/blob/main/LICENSE)
[![docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://madsuite-org.github.io/NLPModelsExtensions.jl/stable)
[![docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://madsuite-org.github.io/NLPModelsExtensions.jl/dev)
[![build](https://github.com/madsuite-org/NLPModelsExtensions.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/madsuite-org/NLPModelsExtensions.jl/actions/workflows/CI.yml)

Extension package for [NLPModels.jl](https://github.com/JuliaSmoothOptimizers/NLPModels.jl).

It defines one root type, `AbstractExtNLPModel{T, M}`, for a batch of `nbatch` NLPs with parameters θ.
The instances share dimensions, sparsity patterns and the bound pattern. Data are matrices with one
column per instance, and θ is an `npar × nbatch` matrix with `npar = 0` by default. An ordinary NLP is
`nbatch = 1` and `npar = 0`, and `ExtNLPModel(nlp)` wraps an `AbstractNLPModel` as one.

```
AbstractExtNLPModel{T, M}
├── meta::ExtNLPModelMeta{T, M}
├── par_meta::ParametricNLPModelMeta
└── counters::Counters
```

- The API evaluates `obj`, `grad`, `cons`, `jac_coord`, `hess_coord`, `jprod`, `jtprod` and `hprod` on matrices.
- The par API evaluates the parameters and the derivatives in θ: `get_par`, `set_par!`, `grad_par`,
  `jac_par_coord`, `hess_par_coord`, the products, and the bound Jacobians such as `lvar_jac_par_coord`.

See the [documentation](https://madsuite-org.github.io/NLPModelsExtensions.jl/dev).
