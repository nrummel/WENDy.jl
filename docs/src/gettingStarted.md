# Getting Started 

The first step to using WENDy.jl is to build the [`WENDyProblem`](@ref) struct. The constructor will precompute all the necessary data and functions to run different optimizers to estimate the unknown parameters $$p$$.
The algorithm only requires a few inputs 
- `tt` : vector of equispaced times $$\{t_m\}_{m=0}^M$$.
- `U` : data matrix where each row is a state vector at each time $$\{\mathbf{u}_m = \boldsymbol{u}(t_m) + \epsilon_m\}_{m=0}^M$$. This makes the size of this matrix $$M+1\times D$$. 
- `f!` : right hand side function for the ordinary system of equations of the form `f!(du, u, p, t)`
- `J` : An integer specifying the length of the unknown parameters vector $$p$$.

```julia
wendyProb = WENDyProblem(tt, U, f!, J)
```

It is important to note that there are optional inputs that are keyword arguments that can help get the best performance from the algorithm. 
- `linearInParameters` : (Default `false`) If the ODE is linear-in-parameters (lip) then one can accelerate our weak-form algorithms by setting this to `true`. This precomputes the parts of the weak form that do not depend on the parameters, which makes function evaluations and the following optimization much faster. 
- `noiseDist` : (Default `Normal`) This specifies whether the noise is additive Gaussian `Normal` or multiplicative LogNormal `LogNormal`. With `LogNormal` the data are log-transformed (nonpositive data are dropped) and the right hand side is transformed accordingly. 
- `params` : (Default `WENDyParameters()`) One can update the hyper-parameters for WENDy via the [`WENDyParameters`](@ref) struct. Of particular interest are the parameters that inform the test function selection algorithm (see [Test Function Selection](@ref)) and those that inform the optimization algorithms (see [Optimization Parameters](@ref))
- `constraints` : (Default `Nothing`) WENDy supports linear box constraints for each parameter, ∀j ∈ [1, ⋯,J], ℓⱼ ≤ pⱼ ≤ uⱼ. Accepts constraints as a list of tuples, [(ℓ₁,u₁), ⋯]. Note: this only is compatible with the TrustRegion solver.
- `ll` : (Default `Warn`) Logging level 

The next step is to solve the WENDy problem. This is done by calling the [`solve`](@ref) function. An initial guess for the parameters, $$p_0$$, is necessary for the local optimization routines to run. It may be necessary to run the WENDy algorithm with multiple initial guesses for best results. 

```julia 
solve(wendyProb, p₀)
```

## Test Function Selection 
WENDy works by transforming the system of equations into its [weak-form](https://en.wikipedia.org/wiki/Weak_formulation). For this purpose, we select test functions of the form:
```math
	\varphi(t ; a)=C \exp \left(-\frac{\eta}{\left[1-(\tfrac{t}{m_t\Delta t} )^2\right]_{+}}\right)
```
where $m_t$ can be thought of as the radius of the support, the constant $C$ normalizes the test function such that $\|\varphi\|_2=1$, and $\eta$ is a shape parameter, and $[\cdot]_{+} = \max (\cdot, 0)$, so that $\varphi(t ; m_t\Delta t)$ is supported only on $[-m_t\Delta t, m_t\Delta t]$.

WENDy.jl attempts to automatically select multiple test functions with radii that balance preserving information while minimizing the effects due to noise. One may want to adjust the following in the `WENDyParameters`:
- `Kmax` - maximum number of test functions allow. This is a hard threshold, and may be aggressive in some cases. Set the Logging Level `ll` in the `WENDyProblem` constructor to `Info`. If the information lost in the SVD reduction gets below 50% then consider increasing the value of `Kmax`. In most cases, the radii of the test functions is more likely cause of poor results. 
- `radiusMinTime` which is a lower bound on the smallest $$m_t$$ considered by WENDy. This parameters has the same units as the `tt` passed when building a `WENDyProblem`. 
- `radiusMaxTime`which is a upper bound on the smallest $$m_t$$ considered by WENDy. This parameters has the same units as the `tt` passed when building a `WENDyProblem`. 

A good idea is to visualize the data yourself, and see how quickly the state variable is changing. It is ok to give WENDy a large range for the test function radii, but some adjustment may be necessary to get the best results. 

The other test function parameters are specific to the heuristic sub-algorithm used to build the test function matrix and in most cases are best left alone. 

## Optimization Parameters
WENDy makes use of several different optimization routines. For the default solver, one may want to adjust the following in the `WENDyParameters` for runtime or accuracy:
- `optimAbstol` : (Default 1e-8) Absolute Error Tolerance
- `optimReltol` : (Default 1e-8) Relative Error Tolerance
- `optimMaxiters` : (Default 500) Maximum Number of Iterations
- `optimTimelimit` : (Default 200.0) Time limit in seconds

## Solver Selection 
WENDy.jl allows for the user to make use of several different solvers. This is done through the keyword argument `solve(wendyProblem, p₀; alg = ...)` in [`solve`](@ref). 
- For the maximum likelihood estimator one should select either:
    - `TrustRegion()` : (Default) Allows for both constrained and unconstrained problems
    - `ARCqK()` : Only for the unconstrained, but may lead to a different solution
- For the Mahalanobis estimator, which minimizes $$m(p) = \tfrac12 r(p)^\top S(p)^{-1} r(p)$$ instead of the likelihood: `TrustRegion(objective=:mahalanobis)` (or `ARCqK(objective=:mahalanobis)`). See [Minimizing the Mahalanobis Distance](@ref).
- `IRLS()` : This is (in general) a more computationally efficient solver that still incorporates covariance information from the weak-form residual, but frames a generalized least squares problem instead of a maximum likelihood estimator. 
- `WLS()` : This simple minimizes the norm of the weak-form residual by posing either linear or nonlinear least squares problem. This is the most appropriate if there is no noise in the system. 
- `HybridTrustRegionOELS(oe)` : Runs `TrustRegion()` and then uses the result to initialize the output error least squares problem `oe` (see below).

## Minimizing the Mahalanobis Distance
The weak form negative log-likelihood that the default solver minimizes has two parts,
```math
\ell(p) = \underbrace{\tfrac12\, r(p)^\top S(p)^{-1} r(p)}_{m(p)} + \tfrac12 \log\det S(p) + \tfrac{KD}{2}\log 2\pi ,
```
where $$r(p)$$ is the weak residual and $$S(p)$$ its covariance. The first part, $$m(p)$$, is the squared Mahalanobis distance of the weak residual from zero. WENDy.jl can minimize it on its own instead of $$\ell$$:
```julia
using WENDy: TrustRegion
sol_m = solve(wendyProb, p₀; alg=TrustRegion(objective=:mahalanobis))
sol_m.p̂   # the Mahalanobis estimate
sol_m.alg # "TrustRegion(objective=:mahalanobis)"
```
The same trust region solver is used as for the maximum likelihood estimator, so box `constraints` are respected, and `params` (tolerances, iteration and time limits) apply as before. `ARCqK(objective=:mahalanobis)` is the unconstrained alternative.

How it relates to the other weak form estimators:
- **Maximum likelihood (`TrustRegion()`)** adds $$\tfrac12\log\det S(p)$$. Its gradient is an extra source of bias when the noise is not small, and $$m$$ does not have it. On the other hand, nothing in $$m$$ penalizes a large covariance, so $$m$$ can also decrease by moving to parameters that make $$S(p)$$ large; check that the estimate is sensible (for example with a forward solve, as in the [Examples](examples.md)).
- **IRLS (`IRLS()`)** holds $$S$$ fixed at the previous iterate and solves a generalized least squares problem. Its fixed point solves $$\nabla r^\top S^{-1} r = 0$$, while the Mahalanobis estimator solves $$\nabla m = 0$$, which has the extra term $$-\tfrac12 y^\top \partial_j S\, y$$ with $$y = S^{-1}r$$ from the dependence of $$S$$ on $$p$$.
- **Cost.** The hessian of $$m$$, `∇²m`, leaves out the curvature of the log-determinant, which is the most expensive part of `∇²ℓ` when there are many parameters. An iteration therefore costs about as much as a maximum likelihood iteration with `approxHessian=true` (see [`WENDyParameters`](@ref)); `approxHessian` itself has no effect here, since `∇²m` is the exact hessian of $$m$$.

On a new problem it is worth computing both estimates from the same initial guess and comparing them (see the Goodwin example in [Examples](examples.md)).

## Output Error Least Squares
A common technique is to minimize the output error, i.e. the difference between the data and a forward solve of the ODE. WENDy.jl provides a simple forward solve least squares solver for comparison as its own problem type. The forward solves use [OrdinaryDiffEq.jl](https://github.com/SciML/OrdinaryDiffEq.jl), which WENDy.jl only loads on request, so it must be loaded first (`using OrdinaryDiffEqRosenbrock` is enough for the default solver, Rodas5P):
```julia
using OrdinaryDiffEq
oe = OutputErrorProblem(tt, U, f!, J; params=params)
sol = solve(oe, p₀)
sol.p̂  # estimated parameters
sol.û₀ # estimated initial condition (nothing unless params.fsU0Free, the default)
```

## Evaluating the Weak Form Likelihood
The weak form negative log-likelihood and its derivatives can be evaluated directly with `ℓ(prob, p)`, `∇ℓ!(g, prob, p)` and `∇²ℓ!(H, prob, p)`, the Mahalanobis distance with [`m`](@ref)`(prob, p)`, `∇m!(g, prob, p)` and `∇²m!(H, prob, p)` (see [`∇m`](@ref) and [`∇²m`](@ref)), and the weak residual with `weakResidual!(r, prob, p)`, `weakJacobian!(∇r, prob, p)` and `weakCovariance(prob, p)`. These are the functions the solvers call, so they can also be handed to an optimizer of your choice:
```julia
using Optim
res = optimize(p -> m(wendyProb, p), (g, p) -> ∇m!(g, wendyProb, p), (H, p) -> ∇²m!(H, wendyProb, p),
    p₀, NewtonTrustRegion())
```

## Compile Time and Registered Functions
WENDy.jl traces `f!` with [Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl) and generates Julia code for the right hand side and its derivatives, including the second derivatives in $$p$$ that the hessians `∇²ℓ` and `∇²m` need. This code is compiled the first time it is called, and the compile time grows faster than linearly with the length of the generated code. For most models this takes seconds. It can take many minutes for a model with many parameters built from a nonlinear scalar function such as a sigmoid or a Hill function: Symbolics differentiates that function from its definition, so every entry of the hessian holds its own expanded copy of, for example, the third derivative of $$1/(1+e^{-s})$$.

The remedy is to tell Symbolics what the function's derivatives are, so they stay single function calls that the generated code computes once and reuses. For example, the Wilson-Cowan model
```math
\dot{x}_k = a_k - b_k x_k + c_k\, S\Big(d_k - \sum_{j=1}^{D} W_{kj} x_j\Big), \qquad S(z) = \frac{1}{1+e^{-z}},
```
with the derivatives of the logistic function written in terms of $$S$$ itself:
```julia
using WENDy, Symbolics   # Symbolics must be in your environment for the two macros

S(z)   = 1 / (1 + exp(-z))
dS(z)  = (s = S(z); s * (1 - s))
d2S(z) = (s = S(z); s * (1 - s) * (1 - 2s))
d3S(z) = (s = S(z); s * (1 - s) * (1 - 6s + 6s^2))
# Symbolics treats each as a function call instead of tracing through it ...
@register_symbolic S(z)
@register_symbolic dS(z)
@register_symbolic d2S(z)
@register_symbolic d3S(z)
# ... and differentiates S → dS → d2S → d3S
@register_derivative S(z) 1 dS(z)
@register_derivative dS(z) 1 d2S(z)
@register_derivative d2S(z) 1 d3S(z)

function f!(du, x, p, t)   # p = [a; b; c; d; W row by row], D states, J = 4D + D² parameters
    D = length(x)
    for k in 1:D
        s = p[3D+k]
        for j in 1:D
            s -= p[4D+(k-1)*D+j] * x[j]
        end
        du[k] = p[k] - p[D+k] * x[k] + p[2D+k] * S(s)
    end
    nothing
end
wendyProb = WENDyProblem(tt, U, f!, 4D + D^2)
```
A few things to keep in mind:
- Register the function and every derivative down to the third: the hessians differentiate $$\nabla_x f$$ twice in $$p$$, so $$S$$ appears there differentiated three times.
- Define and register them at the top level of your script or module, before building the `WENDyProblem`, since the generated code calls them by name.
- They stay ordinary Julia functions, so the data simulation, forward solves and [`OutputErrorProblem`](@ref) use them as usual. The likelihood and its derivatives agree with those of the model written without registration up to rounding.

For the Wilson-Cowan model with $$D = 9$$ states, $$J = 117$$ parameters and 1000 time points, registering $$S$$ shrinks the generated hessian code from 5.8 to 1.25 million characters and the first call of `∇²m` from about 16 minutes to about 1.3 minutes, with the same values to about 1e-15.
