# WENDy.jl

*Weak form Estimation of Nonlinear Dynamics in Julia.*

|**Documentation** |
|:-----------------:|
| [![][docs-stable-img]][docs-stable-url] [![][docs-dev-img]][docs-dev-url] | 


## Installation
The package can be installed with the Julia package manager.
From the Julia REPL, type `]` to enter the Pkg REPL mode and run:

```
pkg> add WENDy
```

## Development
The package, `test/`, `docs/`, `examples/` and `benchmark/` form one [Pkg workspace](https://pkgdocs.julialang.org/v1/toml-files/#The-[workspace]-section) (Julia 1.12 or later): they share a single `Manifest.toml` at the repository root, while the plotting and documentation packages stay out of WENDy's own dependencies. From the repository root:

```
julia --project -e 'using Pkg; Pkg.instantiate()'   # once, for every subproject
julia --project=examples examples/exampleLogistic.jl
julia --project=docs docs/make.jl                   # or: julia --project=docs -e 'using WENDy, LiveServer; servedocs()'
```

On Julia 1.11 each subproject is a separate environment: run `Pkg.instantiate()` in it (its `[sources]` entry points it at this checkout).

## Current features
- Estimation of parameters for ordinary differential equations
- Supports: 
    - Additive Gaussian Noise and Multiplicative LogNormal Noise
    - Ordinary differential equations that are nonlinear in parameters
    - Ordinary differential equations that are inhomogeneous in time
    - Box constraints for parameter spaces
- Provides acceleration for problems that are linear in parameters 
- Estimators: weak form maximum likelihood (default), the Mahalanobis estimator (minimizes ½rᵀS⁻¹r, `TrustRegion(objective=:mahalanobis)`), iteratively reweighted and plain weak form least squares, and output error least squares
- Directly calls robust optimization algorithms that are well suited to an non-convex problems.
- Creates efficient Julia functions for the likelihood function and its derivatives with minimal inputs from the end user.

## Publication
The work comes from [Stephen Becker's group](https://amath.colorado.edu/faculty/becker) and the [MathBio Group](https://www.colorado.edu/project/mathbio/) at University of Colorado Boulder. For further reading find our paper: [WENDy for Nonlinear-in-Parameters ODEs](https://arxiv.org/abs/2502.08881).


[contrib-url]: https://documenter.juliadocs.org/dev/contributing/
[discourse-tag-url]: https://discourse.julialang.org/tags/documenter
[gitter-url]: https://gitter.im/juliadocs/users

[docs-dev-img]: https://img.shields.io/badge/docs-dev-blue.svg
[docs-dev-url]: https://nrummel.github.io/WENDy.jl/dev

[docs-stable-img]: https://img.shields.io/badge/docs-stable-blue.svg
[docs-stable-url]: https://nrummel.github.io/WENDy.jl/stable

[GHA-img]: https://github.com/JuliaDocs/Documenter.jl/workflows/CI/badge.svg
[GHA-url]: https://github.com/JuliaDocs/Documenter.jl/actions?query=workflows/CI

[codecov-img]: https://codecov.io/gh/JuliaDocs/Documenter.jl/branch/master/graph/badge.svg
[codecov-url]: https://codecov.io/gh/JuliaDocs/Documenter.jl

[issues-url]: https://github.com/JuliaDocs/Documenter.jl/issues

[pkgeval-img]: https://juliaci.github.io/NanosoldierReports/pkgeval_badges/D/Documenter.svg
[pkgeval-url]: https://juliaci.github.io/NanosoldierReports/pkgeval_badges/D/Documenter.html