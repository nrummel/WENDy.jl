"""
    WENDyProblem

A WENDyProblem holds the weak form of the parameter inverse problem: the (transformed) data, the test functions, 
the weak form (see LinearWeakForm, NonlinearWeakForm) and a workspace for evaluating the weak form negative 
log-likelihood (see ℓ, ∇ℓ!, ∇²ℓ!) and the weak residual (see weakResidual!, weakJacobian!, weakCovariance).
For the output error (forward solve) least squares problem see OutputErrorProblem.

# Constructor 
    WENDyProblem(
        _tt::AbstractVector{<:Real}, 
        U::AbstractVecOrMat{<:Real}, 
        _f!::Function, 
        J::Int; 
        linearInParameters::Bool=false, 
        noiseDist::Type{<:Distribution}=Normal, 
        params::WENDyParameters=WENDyParameters(), 
        constraints::Union{Nothing,AbstractVector{Tuple{<:Real,<:Real}}}=nothing, 
        σ::Union{Nothing,Real,AbstractVector{<:Real}}=nothing,
        ll::LogLevel=Warn,
        testFunctions::Union{Nothing,FixedTestFunctions}=nothing
    )
## Arguments 
- _tt::AbstractVector{<:Real} : vector of times (equispaced)
- U::AbstractVecOrMat{<:Real} : Corrupted state variable data 
- _f!::Function : Right hand-side of the differential equation
    Must be of the form f!(du, u, p, t)
- J::Int : number of parameters (to be estimated)
- linearInParameters::Bool=false : (optional) specify whether the right hand side is `linear in parameters' for improved computational efficiency. Affine counts: f(u, p, t) = f₀(u, t) + F(u, t)p, e.g. du[1] = u[2] with no parameter (checked when the problem is built: an ArgumentError if f is not affine in p)
- noiseDist::Type{<:Distribution}=Normal : (optional) specify the distribution of the measurement noise. Choose either Normal for additive Gaussian noise of LogNormal for multiplicative LogNormal noise.
- params::WENDyParameters : (optional) struct of hyper-parameters for the WENDy Algorithm (see the doc for WENDyParameters)
- constraints=nothing : (optional) Linear box constraints for each parameter, ∀j ∈ [1, ⋯,J], ℓⱼ ≤ pⱼ ≤ uⱼ. Accepts constraints as a list of tuples, [(ℓ₁,u₁), ⋯]. Note: this only is compatible with the TrustRegion solver.
- σ=nothing : (optional) the exact noise level, a vector with one standard deviation per state variable or a scalar
    for the same one in every state. When given, it is used everywhere in place of the estimate (L, S and every solver
    and covariance built on them) and the noise is not estimated. With noiseDist = LogNormal it is the standard deviation
    of the log noise (of log U), as the estimate would be. It must be positive and have length D.
- ll::LogLevel=Warn : (optional) see additional algorithm information by setting ll=Info
- testFunctions::Union{Nothing,FixedTestFunctions}=nothing : (optional) fixed test functions, built once (see
  FixedTestFunctions) and evaluated on tt, instead of test functions picked from this data (radii from U, the SVD and K
  at this grid). With them Φ and Φ̇ depend only on tt, so problems built from different noise realizations, or from
  different numbers of time points on the same interval, use the same continuous test functions; the radius and
  SVD parameters in params are then not used

It can also be built from data that was already transformed and its weak form (e.g. to rebuild a saved problem) with 
    WENDyProblem(tt, X, Φ, Φ̇, σ, b, wform::WeakForm, params::WENDyParameters; noiseDist=Normal, constraints=nothing, σKnown=false, ll=Warn)
where wform = weakForm(f!, tt, X, Φ, Φ̇, σ, b, J; linearInParameters, noiseDist). σKnown only records where σ came from.

# Fields
- dims::WENDyDims : the sizes D (state variables), J (parameters), Mp1 (time points), K (test functions) and KD = K*D
- tt, X : times and data (X = log(U) for LogNormal noise, with nonpositive data removed)
- Φ, Φ̇ : test function matrices Φ and Φ̇
- σ : noise level in each state variable, estimated from the data or given (the σ keyword)
- σKnown : true when σ was given, false when it was estimated
- b : -vec(V′X)
- noiseDist : the noise model the problem was built for, Normal or LogNormal
- constraints : vector of tuples containing linear constraints for each parameter
- ws::WENDyWorkspace : the weak form and shared state for ℓ(p), ∇ℓ(p) and ∇²ℓ(p)
"""
struct WENDyProblem
    dims::WENDyDims # D, J, Mp1, K and KD, shared with the weak form and the workspace
    tt::Vector{Float64}
    X::Matrix{Float64}
    Φ::Matrix{Float64}
    Φ̇::Matrix{Float64}
    σ::Vector{Float64}
    σKnown::Bool # σ given by the user (true) or estimated from the data (false)
    b::Vector{Float64}
    noiseDist::Type{<:Distribution}
    constraints::Union{Nothing,AbstractVector{Tuple{<:Real,<:Real}}}
    ws::WENDyWorkspace
end
## constructor from transformed data and its weak form
function WENDyProblem(
    tt::AbstractVector{<:Real}, X::AbstractMatrix{<:Real}, Φ::AbstractMatrix{<:Real}, Φ̇::AbstractMatrix{<:Real}, 
    σ::AbstractVector{<:Real}, b::AbstractVector{<:Real}, wform::WeakForm, params::WENDyParameters; 
    noiseDist::Type{<:Distribution}=Normal, constraints::Union{Nothing,AbstractVector{<:Tuple{<:Real,<:Real}}}=nothing, 
    σKnown::Bool=false, ll::LogLevel=Warn
)
    with_logger(ConsoleLogger(stderr, ll)) do
        @info "  Building workspace"
        WENDyProblem(wform.dims, tt, X, Φ, Φ̇, σ, σKnown, b, noiseDist, constraints, WENDyWorkspace(wform, params))
    end
end
# noise models: LogNormal noise is Normal noise on log(U), so only the data and rhs are transformed
_transformData(::Type{Normal}, tt::AbstractVector{<:Real}, U::AbstractMatrix{<:Real}) = tt, U
function _transformData(::Type{LogNormal}, tt::AbstractVector{<:Real}, U::AbstractMatrix{<:Real})
    ix = findall(all(um .> 0) for um in eachrow(U))
    if length(ix) < size(U, 1)
        @info " Removing data that is zero so that logrithms are well defined: $(size(U, 1) - length(ix)) data point(s) are invalid"
    end
    tt[ix], log.(U[ix,:])
end
# the noise level: estimated from the (transformed) data, or the given one checked and expanded to one per state
_noiseLevel(::Nothing, X::AbstractMatrix{<:Real}) = estimate_std(X)
_noiseLevel(σ::Real, X::AbstractMatrix{<:Real}) = _noiseLevel(fill(σ, size(X, 2)), X)
function _noiseLevel(σ::AbstractVector{<:Real}, X::AbstractMatrix{<:Real})
    D = size(X, 2)
    length(σ) == D || throw(DimensionMismatch("σ has length $(length(σ)), the data has D = $D state variables"))
    all(s -> isfinite(s) && s > 0, σ) || throw(ArgumentError("σ must be positive and finite, got σ = $σ"))
    Vector{Float64}(σ)
end
## constructor
function WENDyProblem(
    _tt::AbstractVector{<:Real}, 
    U::AbstractVecOrMat{<:Real}, 
    _f!::Function, 
    J::Int;
    linearInParameters::Bool=false, 
    noiseDist::Type{<:Distribution}=Normal, 
    params::WENDyParameters=WENDyParameters(),
    constraints::Union{Nothing,AbstractVector{<:Tuple{<:Real,<:Real}}}=nothing,
    σ::Union{Nothing,Real,AbstractVector{<:Real}}=nothing,
    ll::LogLevel=Warn,
    testFunctions::Union{Nothing,FixedTestFunctions}=nothing
)
    with_logger(ConsoleLogger(stderr, ll)) do
        @info "Building WENDyProblem"
        U = U isa AbstractVector ? reshape(U, length(U), 1) : U
        tt, X = _transformData(noiseDist, _tt, U)
        σKnown = !isnothing(σ)
        @info σKnown ? "  Use the given noise level in each dimension" : "  Estimate the noise in each dimension"
        σ = _noiseLevel(σ, X)
        @info "  σ = $σ"
        Φ, Φ̇ = isnothing(testFunctions) ? getTestFunctionMatrices(tt, X, params; ll=ll) : getTestFunctionMatrices(tt, testFunctions; ll=ll)
        @info "  Building the LHS to the residual"
        b = vec(-Φ̇ * X)
        @info "  Build the weak form from symbolic expressions of the ODE"
        wform = weakForm(_f!, tt, X, Φ, Φ̇, σ, b, J; linearInParameters=linearInParameters, noiseDist=noiseDist)
        return WENDyProblem(tt, X, Φ, Φ̇, σ, b, wform, params; noiseDist=noiseDist, constraints=constraints, σKnown=σKnown, ll=ll)
    end
end
## weak form negative log-likelihood, its gradient and hessian
"""
    ℓ(prob::WENDyProblem, p)

Weak form negative log-likelihood ℓ(p) = ½rᵀS⁻¹r + ½log|S| + (KD/2)log(2π), where r(p) is the weak residual and S(p) its covariance.
This is half the paper's ℓ(p) = logdet S + rᵀS⁻¹r plus a constant (same minimizer); kept for comparison with earlier results.
"""
ℓ(prob::WENDyProblem, p::AbstractVector{<:Real}) = ℓ(prob.ws, p)
"""
    ∇ℓ(prob::WENDyProblem, p)
    ∇ℓ!(gradℓ, prob::WENDyProblem, p)

Gradient of the weak form negative log-likelihood (∇ℓ! writes it into gradℓ)
"""
∇ℓ(prob::WENDyProblem, p::AbstractVector{<:Real}) = ∇ℓ(prob.ws, p)
∇ℓ!(gradℓ::AbstractVector{<:Real}, prob::WENDyProblem, p::AbstractVector{<:Real}) = gradℓ .= ∇ℓ(prob, p)
"""
    ∇²ℓ(prob::WENDyProblem, p)
    ∇²ℓ!(hessℓ, prob::WENDyProblem, p)

Hessian of the weak form negative log-likelihood (∇²ℓ! writes it into hessℓ)
"""
∇²ℓ(prob::WENDyProblem, p::AbstractVector{<:Real}) = ∇²ℓ(prob.ws, p)
∇²ℓ!(hessℓ::AbstractMatrix{<:Real}, prob::WENDyProblem, p::AbstractVector{<:Real}) = hessℓ .= ∇²ℓ(prob, p)
## the Mahalanobis distance, its gradient and hessian
"""
    m(prob::WENDyProblem, p)

Mahalanobis distance of the weak residual from zero, m(p) = ½r(p)ᵀS(p)⁻¹r(p): the weak form negative log-likelihood
without its log-determinant (and constant), ℓ(p) = m(p) + ½log|S(p)| + (KD/2)log(2π). Its minimizer is the Mahalanobis
estimator, which solve computes with `alg=TrustRegion(objective=:mahalanobis)` (see TrustRegion).
"""
m(prob::WENDyProblem, p::AbstractVector{<:Real}) = m(prob.ws, p)
"""
    ∇m(prob::WENDyProblem, p)
    ∇m!(gradm, prob::WENDyProblem, p)

Gradient of the Mahalanobis distance m(p) = ½rᵀS⁻¹r (∇m! writes it into gradm):
∂ⱼm = ∂ⱼrᵀy - ½yᵀ∂ⱼS y with y = S⁻¹r. The second term is what separates it from the IRLS step, which holds S fixed.
"""
∇m(prob::WENDyProblem, p::AbstractVector{<:Real}) = ∇m(prob.ws, p)
∇m!(gradm::AbstractVector{<:Real}, prob::WENDyProblem, p::AbstractVector{<:Real}) = gradm .= ∇m(prob, p)
"""
    ∇²m(prob::WENDyProblem, p)
    ∇²m!(hessm, prob::WENDyProblem, p)

Hessian of the Mahalanobis part m(p) = ½rᵀS(p)⁻¹r of the weak form negative log-likelihood, so
∇²ℓ = ∇²m + ∇²(½log|S|). This is the approximate hessian used with approxHessian = true (see WENDyParameters), and
the exact hessian when minimizing m itself (`TrustRegion(objective=:mahalanobis)`).
"""
∇²m(prob::WENDyProblem, p::AbstractVector{<:Real}) = ∇²m(prob.ws, p)
∇²m!(hessm::AbstractMatrix{<:Real}, prob::WENDyProblem, p::AbstractVector{<:Real}) = hessm .= ∇²m(prob, p)
## weak residual, its jacobian and covariance
"""
    weakResidual(prob::WENDyProblem, p)
    weakResidual!(r, prob::WENDyProblem, p)

Weak residual r(p) = g(p) - b (weakResidual! writes it into r)
"""
weakResidual(prob::WENDyProblem, p::AbstractVector{<:Real}) = _r(prob.ws.wform, p)
weakResidual!(r::AbstractVector{<:Real}, prob::WENDyProblem, p::AbstractVector{<:Real}) = r .= weakResidual(prob, p)
"""
    weakJacobian(prob::WENDyProblem, p)
    weakJacobian!(∇r, prob::WENDyProblem, p)

Jacobian of the weak residual wrt p (weakJacobian! writes it into ∇r)
"""
weakJacobian(prob::WENDyProblem, p::AbstractVector{<:Real}) = copy(_∇r(prob.ws.wform, p))
weakJacobian!(∇r::AbstractMatrix{<:Real}, prob::WENDyProblem, p::AbstractVector{<:Real}) = ∇r .= _∇r(prob.ws.wform, p)
"""
    weakCovariance(prob::WENDyProblem, p)

Covariance of the weak residual S(p) = (1-δ)L(p)L(p)ᵀ + δI
"""
weakCovariance(prob::WENDyProblem, p::AbstractVector{<:Real}) = copy(_update!(prob.ws, p).S)
## uncertainty of the estimate
"""
    Ĉ(prob::WENDyProblem, p̂)
    Ĉ(prob::WENDyProblem, sol::WENDySolution)

Covariance of the estimate from linearizing the weak form at p̂: Ĉ = (∇ₚgᵀ S⁻¹ ∇ₚg)⁻¹, where ∇ₚg = ∇ₚr is the
jacobian of the weak residual and S(p̂) its covariance
"""
function Ĉ(prob::WENDyProblem, p::AbstractVector{<:Real})
    ∇g = weakJacobian(prob, p)
    Matrix(inv(Symmetric(∇g' * (_update!(prob.ws, p).Sfact \ ∇g))))
end
"""
    C_cons(prob::WENDyProblem, p̂)
    C_cons(prob::WENDyProblem, sol::WENDySolution)

Conservative covariance of the estimate C_cons = ∇ₚg⁺ S ∇ₚg⁺ᵀ ⪰ Ĉ at p̂, the one used for the intervals reported
in the paper
"""
function C_cons(prob::WENDyProblem, p::AbstractVector{<:Real})
    ∇g⁺ = pinv(weakJacobian(prob, p))
    Matrix(Symmetric(∇g⁺ * _update!(prob.ws, p).S * ∇g⁺'))
end
"""
    C_∇²ℓ(prob::WENDyProblem, p̂)
    C_∇²ℓ(prob::WENDyProblem, sol::WENDySolution)

Covariance of the estimate from the curvature of the weak negative log-likelihood at p̂: (∇²ₚℓ)⁻¹
"""
# ℓ here is the negative log-likelihood itself (½rᵀS⁻¹r + ½log|S| + const), so its inverse hessian is the
# asymptotic covariance; with the paper's ℓ = logdet S + rᵀS⁻¹r (twice this) it would be 2(∇²ₚℓ)⁻¹
C_∇²ℓ(prob::WENDyProblem, p::AbstractVector{<:Real}) = Matrix(inv(Symmetric(∇²ℓ(prob, p))))
for C in (:Ĉ, :C_cons, :C_∇²ℓ)
    @eval $C(prob::WENDyProblem, sol::WENDySolution) = $C(prob, sol.p̂)
end
