## Solvers
abstract type AbstractWENDySolver<:Function end
# the iterates always start at p₀
_fromStart(p₀, iterates) = !isempty(iterates) && iterates[:,1] == p₀ ? iterates : hcat(p₀, iterates)
_solution(alg, p₀, p̂, iterations, iterates, retcode, start; û₀=nothing) =
    WENDySolution(p̂, û₀, iterations, _fromStart(p₀, iterates), retcode, time() - start, _algName(alg))
# statuses of the underlying packages
_retcode(r::Optim.MultivariateOptimizationResults) = Optim.converged(r) ? :success :
    Optim.iteration_limit_reached(r) ? :maxiters : r.stopped_by.time_limit ? :timelimit : :failed
_retcode(status::Symbol) = status in (:first_order, :acceptable) ? :success : # JSOSolvers / AdaptiveRegularization
    status == :max_iter ? :maxiters : status == :max_time ? :timelimit : :failed
_retcode(rc::NonlinearSolve.ReturnCode.T) = NonlinearSolve.SciMLBase.successful_retcode(rc) ? :success :
    rc == NonlinearSolve.ReturnCode.MaxIters ? :maxiters : rc == NonlinearSolve.ReturnCode.MaxTime ? :timelimit : :failed
## IRLS: iteratively reweighted least squares
# With Cholesky S(pⁿ⁻¹) = CCᵀ held fixed, pⁿ minimizes ½‖C⁻¹r(p)‖²
# timeLeft bounds the inner nonlinear least squares solve, so IRLS as a whole stays within params.optimTimelimit
function _irlsStep(prob::WENDyProblem, pnm1::AbstractVector{<:Real}, params::WENDyParameters; ll::LogLevel=Warn, timeLeft::Real=params.optimTimelimit)
    with_logger(ConsoleLogger(stderr,ll)) do
        ws = try
            _update!(prob.ws, pnm1)
        catch
            nothing
        end
        if isnothing(ws) || !(ws.Sfact isa Cholesky)
            @warn "The covariance calculation failed most likely because S ⊁ 0 "
            return fill(NaN, prob.dims.J)
        end
        _irlsStep(ws.wform, prob, ws.Sfact.L, pnm1, params, timeLeft)
    end
end
# r(p) = Gp - b, so this is a linear least squares problem
function _irlsStep(wform::LinearWeakForm, prob::WENDyProblem, C::AbstractMatrix{<:Real}, pnm1::AbstractVector{<:Real}, params::WENDyParameters, timeLeft::Real)
    pn = (C \ wform.G) \ (C \ wform.b)
    @info "  objective_value = $(norm(C \ (wform.G*pn - wform.b))^2/2)"
    pn
end
function _irlsStep(wform::NonlinearWeakForm, prob::WENDyProblem, C::AbstractMatrix{<:Real}, pnm1::AbstractVector{<:Real}, params::WENDyParameters, timeLeft::Real)
    @info "  Running local optimization method"
    out = nonlinearLeastSquares(
        (r, p) -> r .= C \ weakResidual(prob, p),
        (∇r, p) -> ∇r .= C \ weakJacobian(prob, p),
        prob.dims.KD, pnm1, params;
        reltol=params.nlsReltol, abstol=params.nlsAbstol, maxiters=params.nlsMaxiters, maxtime=max(timeLeft, 0.0)
    )
    @info "  iterations = $(out.iterations)"
    out.p̂
end
struct IRLS<:AbstractWENDySolver end
function (alg::IRLS)(prob::WENDyProblem, p₀::AbstractVector{<:AbstractFloat}, params::WENDyParameters;
    ll::LogLevel=Warn, iterll::LogLevel=Warn, maxIt::Int=1000, kwargs...
)
    start = time()
    with_logger(ConsoleLogger(stderr,ll)) do
        reltol,abstol = params.optimReltol, params.optimAbstol
        (; J) = prob.dims
        iterates = zeros(J, 0)
        pnm1 = p₀
        for n = 1:maxIt
            @info "Iteration $n"
            pn = _irlsStep(prob, pnm1, params; ll=iterll, timeLeft=params.optimTimelimit - (time() - start))
            if any(isnan.(pn))
                @warn "Optimization method failed"
                return _solution(alg, p₀, pn, n, iterates, :failed, start)
            end
            iterates = hcat(iterates, pn)
            resNorm = norm(pnm1 - pn)
            if resNorm / norm(pnm1) < reltol || resNorm < abstol
                @info "  Convergence Criterion met: ‖pⁿ - pⁿ⁻¹‖ = $resNorm"
                return _solution(alg, p₀, pn, n, iterates, :success, start)
            end
            if time() - start >= params.optimTimelimit
                @warn "Time limit met for IRLS"
                return _solution(alg, p₀, pn, n, iterates, :timelimit, start)
            end
            pnm1 = pn
        end
        @warn "Maxiteration met for IRLS"
        return _solution(alg, p₀, pnm1, maxIt, iterates, :maxiters, start)
    end
end
## Second order solvers over ℓ(p) (objective = :likelihood, the default) or over the Mahalanobis distance m(p)
## (objective = :mahalanobis): objective(p), gradient!(grad, p) and hessian!(hess, p) of the one chosen
const OBJECTIVES = (:likelihood, :mahalanobis)
function _checkObjective(objective::Symbol)
    objective in OBJECTIVES || throw(ArgumentError("objective must be one of $(OBJECTIVES), got :$objective"))
    objective
end
function _secondOrder(prob::WENDyProblem, params::WENDyParameters, objective::Symbol=:likelihood)
    # ∇²m is the exact hessian of m, so approxHessian does not apply to it
    objective == :mahalanobis && return (p -> m(prob, p), (g, p) -> ∇m!(g, prob, p), (H, p) -> ∇²m!(H, prob, p))
    (
        p -> ℓ(prob, p),
        (gradℓ, p) -> ∇ℓ!(gradℓ, prob, p),
        # the approximate hessian drops the log-det curvature: ∇²ℓ = ∇²m + ∇²logdet, see ∇²ℓ in wendyWeakLikelihood.jl
        params.approxHessian ? (hessℓ, p) -> ∇²m!(hessℓ, prob, p) : (hessℓ, p) -> ∇²ℓ!(hessℓ, prob, p)
    )
end
# the solver's name in WENDySolution.alg: the type, and the objective when it is not the default
_algName(alg) = string(nameof(typeof(alg)))
# params.optimStepTol for the JSOSolvers / AdaptiveRegularization solvers: check!(stats, step, x) is called from their
# callback with the size of the iteration's step and the current iterate; when step ≤ optimStepTol·(1 + ‖x‖) it sets
# stats.status = :user (which stops both) and hit[] = true, so that the stop is reported as :success (a :user status set
# by the solver itself, e.g. ARCqK after too many unsuccessful steps, stays :failed).
# tron (constrained TrustRegion) passes the step it computed, ‖solver.s‖, whether it was accepted or not: at the
# round-off floor of the objective it rejects every step, so the accepted steps alone never become small (the last one
# can be 1e-7 while the rejected ones shrink to nothing), and a rejected step is not a move of size 0. ARCqK calls the
# callback only after successful iterations, so it passes ‖xₖ - xₖ₋₁‖.
function _stepStop(params::WENDyParameters)
    tol = params.optimStepTol
    hit = Ref(false)
    function check!(stats, step::Real, x)
        if tol > 0 && stats.status == :unknown && step <= tol * (1 + norm(x))
            stats.status = :user
            hit[] = true
        end
        nothing
    end
    check!, hit
end
# These solvers accept a hessian vector product, so we build one that only recomputes H when p changes
function _hessianVectorProduct(hessian!::Function, J::Int)
    pH = fill(NaN, J)
    H = zeros(J, J)
    function Hv!(Hv, p, v; obj_weight=1.0)
        if pH != p
            hessian!(H, p)
            pH .= p
        end
        Hv .= H*v * obj_weight
        Hv
    end
end
## unconstrained
function _trustRegion_unconstrained(
    objective::Function, gradient!::Function, hessian!::Function, p₀::AbstractVector{<:Real}, params::WENDyParameters;
    kwargs...
)
    res = optimize(
        objective, gradient!, hessian!,
        p₀, NewtonTrustRegion(),
        Optim_Options(
            x_reltol=params.optimReltol, x_abstol=params.optimAbstol, iterations=params.optimMaxiters, time_limit=params.optimTimelimit,
            store_trace=true, extended_trace=true
        )
    )
    (; p̂=res.minimizer, iterations=res.iterations, iterates=reduce(hcat, t.metadata["x"] for t in res.trace), retcode=_retcode(res))
end
## constrained
function _trustRegion_constrained(
    objective::Function, gradient!::Function, hessian!::Function, p₀::AbstractVector{<:Real}, params::WENDyParameters, constraints::AbstractVector{<:Tuple{<:Real,<:Real}},
    dims::WENDyDims; kwargs...
)
    (; J) = dims
    # this solver expects the gradient in this form
    objgrad!(gradℓ, p) = (gradient!(gradℓ, p); (objective(p), gradℓ))
    # store iterates in a callback
    iterates = zeros(J, 0)
    stepStop!, stepHit = _stepStop(params)
    _clbk(nlp, slvr, stats) = (iterates = hcat(iterates, slvr.x); stats.iter > 0 && stepStop!(stats, norm(slvr.s), slvr.x); nothing)
    lower = [Float64(r[1]) for r in constraints]
    upper = [Float64(r[2]) for r in constraints]
    nlp = NLPModel(p₀, lower, upper, objective; objgrad=objgrad!, hprod=_hessianVectorProduct(hessian!, J))
    out = tron(
        nlp,
        verbose=:show_trace in keys(kwargs) ? 1 : 0,
        callback=_clbk,
        atol=params.optimAbstol,
        rtol=params.optimReltol,
        max_iter=params.optimMaxiters,
        max_time=params.optimTimelimit
    )
    (; p̂=out.solution, iterations=out.iter, iterates, retcode=stepHit[] ? :success : _retcode(out.status))
end
"""
    TrustRegion(; objective=:likelihood)

Trust region solver (the default of solve). It minimizes the weak form negative log-likelihood ℓ (`objective=:likelihood`,
the weak form MLE) or the Mahalanobis distance m(p) = ½rᵀS⁻¹r (`objective=:mahalanobis`, see m). Box constraints of the
WENDyProblem are respected either way. With `:likelihood`, params.approxHessian swaps ∇²ℓ for ∇²m (see
WENDyParameters); with `:mahalanobis` the hessian is ∇²m, which is exact there. With constraints (JSOSolvers' tron) it
stops on the gradient test (optimAbstol, optimReltol) or, when params.optimStepTol > 0, on a small computed step (accepted or not); without
them (Optim's NewtonTrustRegion) it stops on step size through x_reltol = optimReltol, x_abstol = optimAbstol, and
optimStepTol is not used.
"""
struct TrustRegion<:AbstractWENDySolver
    objective::Symbol
    TrustRegion(; objective::Symbol=:likelihood) = new(_checkObjective(objective))
end
_algName(alg::TrustRegion) = alg.objective == :likelihood ? "TrustRegion" : "TrustRegion(objective=:$(alg.objective))"
function (alg::TrustRegion)(prob::WENDyProblem, p₀::AbstractVector{<:Real}, params::WENDyParameters; kwargs...)
    start = time()
    objective, gradient!, hessian! = _secondOrder(prob, params, alg.objective)
    out = isnothing(prob.constraints) ?
        _trustRegion_unconstrained(objective, gradient!, hessian!, p₀, params; kwargs...) :
        _trustRegion_constrained(objective, gradient!, hessian!, p₀, params, prob.constraints, prob.dims; kwargs...)
    _solution(alg, p₀, out.p̂, out.iterations, out.iterates, out.retcode, start)
end
## adaptive regularization with cubics
"""
    ARCqK(; objective=:likelihood)

Adaptive regularization with cubics (unconstrained only) over ℓ (`objective=:likelihood`) or the Mahalanobis distance
m (`objective=:mahalanobis`), as for TrustRegion. Stops on the gradient test (optimAbstol, optimReltol) or, when
params.optimStepTol > 0, on a small accepted step.
"""
struct ARCqK<:AbstractWENDySolver
    objective::Symbol
    ARCqK(; objective::Symbol=:likelihood) = new(_checkObjective(objective))
end
_algName(alg::ARCqK) = alg.objective == :likelihood ? "ARCqK" : "ARCqK(objective=:$(alg.objective))"
function (alg::ARCqK)(prob::WENDyProblem, p₀::AbstractVector{<:Real}, params::WENDyParameters; kwargs...)
    start = time()
    objective, gradient!, hessian! = _secondOrder(prob, params, alg.objective)
    (; J) = prob.dims
    objgrad!(gradℓ, p) = (gradient!(gradℓ, p); (objective(p), gradℓ))
    iterates = zeros(J, 0)
    # every callback after the first follows a successful iteration (after too many unsuccessful ones AdaptiveRegularization
    # has already set :user itself, which _stepStop leaves alone)
    stepStop!, stepHit = _stepStop(params)
    xprev = float.(collect(p₀))
    _clbk(nlp, solver, stats) = begin
        iterates = hcat(iterates, stats.solution)
        stats.iter > 0 && stepStop!(stats, norm(stats.solution - xprev), stats.solution)
        xprev .= stats.solution
        nothing
    end
    nlp = NLPModel(p₀, objective; objgrad=objgrad!, hprod=_hessianVectorProduct(hessian!, J))
    out = ARCqKOp(
        nlp,
        verbose=:show_trace in keys(kwargs) ? kwargs.show_trace : false,
        callback=_clbk,
        atol=params.optimAbstol,
        rtol=params.optimReltol,
        max_iter=params.optimMaxiters,
        max_time=params.optimTimelimit,
    )
    _solution(alg, p₀, out.solution, out.iter, iterates, stepHit[] ? :success : _retcode(out.status), start)
end
## HEIV: the Mahalanobis estimator of a linear (or affine) weak form as an eigenvector fixed point
## With q = [1; p], r = Ūq (Ū = [-b G]) and S(q) = (1-δ)∑ₐᵦqₐqᵦL̃ₐL̃ᵦᵀ + δq₁²I (L̃₀ = L₀, L̃ⱼ = ∂ⱼL; equal to S(p) on
## q₁ = 1), m = ½qᵀŪᵀS⁻¹Ūq is homogeneous of degree 0 in q and its gradient is (A - E)q with
##     A = ŪᵀS⁻¹Ū,   E = (1-δ)ZᵀZ + δ‖w‖²e₁e₁ᵀ,   Z = [L̃₀ᵀw ⋯ L̃_Jᵀw],   w = S⁻¹r,
## and qᵀEq = qᵀAq. A stationary point of m is a generalized eigenvector of Av = λEv with λ = 1 (Leedan and Meer's
## HEIV; Chojnacki et al.'s FNS takes eigenvectors of A - E instead). The iteration solves the pencil at the current
## point, rescales the chosen eigenvector to q₁ = 1 and repeats. It is not a descent method: at a minimizer the pencil
## can have eigenvalues below 1 (directions where the data barely inform p) and the plain iteration then walks away.
## Hence the safeguard: two candidates, the eigenvectors of the smallest λ and of the λ closest to 1; the one with
## lower m is taken if it does not increase m (beyond round-off) and lies in the box, otherwise the step towards each
## candidate in turn (cut at the box) is halved up to three times; when nothing decreases m the rest of the solve is handed to
## TrustRegion(objective=:mahalanobis).
## One factorization of S per point, shared by m, w and A. Z costs one pass through Φ and B (_∇Lᵀy).
"""
    HEIV(; fallback=:trustregion)

Minimizes the Mahalanobis distance m(p) = ½rᵀS⁻¹r (the same estimator as `TrustRegion(objective=:mahalanobis)`) by the
safeguarded heteroscedastic errors-in-variables fixed point iteration: at each point solve the J+1 dimensional
generalized eigenproblem whose eigenvector with eigenvalue 1 is a stationary point of m, and step to an eigenvector
that lowers m. Only for problems with `linearInParameters=true` (an ArgumentError otherwise). Each iteration costs
about one factorization of S, like a step of the trust region solver, and it usually needs far fewer of them.

When neither candidate lowers m, the rest of the solve goes to `TrustRegion(objective=:mahalanobis)` with the
iterations and time left (`fallback=:trustregion`), or the solve stops with `:failed` (`fallback=:none`); the
solution's `alg` says whether it was handed off. Box constraints: a candidate outside the box is not taken; the step
towards it stops at the boundary (and is halved from there), and the fallback respects the box, so a minimizer on the
boundary is found by the fallback. Stops with `:success` when a full (not halved) step is small (optimReltol,
optimAbstol), or when it no longer changes m beyond its round-off; then one Newton step on ∇m and ∇²m (taken if it
does not increase m) makes p̂ as accurate as the trust region solver's.
"""
struct HEIV<:AbstractWENDySolver
    fallback::Symbol
    function HEIV(; fallback::Symbol=:trustregion)
        fallback in (:trustregion, :none) || throw(ArgumentError("fallback must be :trustregion or :none, got :$fallback"))
        new(fallback)
    end
end
# a strategy of our own (sharing the blocks), so building S at trial points leaves the problem's workspace alone
_freshCovariance(c::BlockCovariance) = BlockCovariance(c.P)
_freshCovariance(::CovarianceStrategy) = FactorCovariance()
# m, the factorization of S and w = S⁻¹r at p, or nothing where S is not positive definite (or p is not finite)
function _heivState(wf::LinearWeakForm, cov::CovarianceStrategy, δ::Real, p::AbstractVector{<:Real})
    all(isfinite, p) || return nothing
    Sfact = cholesky!(Symmetric(_covariance!(cov, wf, p, δ)); check=false)
    issuccess(Sfact) || return nothing
    r = _r(wf, p)
    w = Sfact \ r
    (; p, Sfact, w, m=dot(r, w)/2)
end
_heivM(s) = isnothing(s) ? Inf : s.m
# A = ŪᵀS⁻¹Ū and E at the state s (see above): ∇m(p) = ((A - E)q)[2:end] with q = [1; p]
function _heivPencil(wf::LinearWeakForm, s, Ū::AbstractMatrix, δ::Real)
    Zₐ = s.Sfact.U' \ Ū
    Zₑ = [wf.L₀' * s.w  _∇Lᵀy(wf.Φ, wf.B, s.w, wf.dims)]
    E = (1-δ) .* (Zₑ' * Zₑ)
    E[1,1] += δ * dot(s.w, s.w)
    Symmetric(Zₐ' * Zₐ), Symmetric(E)
end
# the candidates of the pencil Av = λEv at the state s: the eigenvectors of the smallest λ and of the λ closest to 1,
# rescaled to q₁ = 1. eigen(E, A) (A positive definite) gives μ = 1/λ.
function _heivCandidates(wf::LinearWeakForm, s, Ū::AbstractMatrix, δ::Real)
    A, E = _heivPencil(wf, s, Ū, δ)
    μ, V = try
        eigen(E, A)
    catch e
        e isa Union{PosDefException,LAPACKException} || rethrow()
        return Vector{Float64}[]
    end
    [V[2:end, i] ./ V[1, i] for i in unique([argmax(μ), argmin(abs.(1 ./ μ .- 1))])]
end
# the largest α ≤ 1 with p + αd in the box (p is in it)
function _boxStep(p::AbstractVector, d::AbstractVector, constraints)
    isnothing(constraints) && return 1.0
    α = 1.0
    for (pⱼ, dⱼ, (lo, hi)) in zip(p, d, constraints)
        dⱼ > 0 && (α = min(α, (hi - pⱼ) / dⱼ))
        dⱼ < 0 && (α = min(α, (lo - pⱼ) / dⱼ))
    end
    max(α, 0.0)
end
# the Newton step from p when ∇²m is positive definite, the step stays in the box and m(p⁺) ≤ mmax; otherwise nothing
function _heivPolish(prob::WENDyProblem, p::AbstractVector, mmax::Real, constraints)
    H = cholesky(Symmetric(∇²m(prob, p)); check=false)
    issuccess(H) || return nothing
    p⁺ = p - H \ ∇m(prob, p)
    all(isfinite, p⁺) && _boxStep(p, p⁺ - p, constraints) >= 1 && m(prob, p⁺) <= mmax ? p⁺ : nothing
end
_withBudget(params::WENDyParameters, maxiters::Int, timelimit::Real) = WENDyParameters(;
    (k => getfield(params, k) for k in fieldnames(WENDyParameters))..., optimMaxiters=maxiters, optimTimelimit=timelimit)
function (alg::HEIV)(prob::WENDyProblem, p₀::AbstractVector{<:Real}, params::WENDyParameters; kwargs...)
    start = time()
    wf = prob.ws.wform
    wf isa LinearWeakForm || throw(ArgumentError("HEIV needs a problem built with linearInParameters=true (a right-hand side " *
        "linear or affine in p); for this one use TrustRegion(objective=:mahalanobis)"))
    δ, cons = prob.ws.diagReg, prob.constraints
    cov = _freshCovariance(prob.ws.cov)
    Ū = [-wf.b wf.G]
    p = collect(Float64, p₀)
    isnothing(cons) || (p = clamp.(p, first.(cons), last.(cons)))
    s = _heivState(wf, cov, δ, p)
    iterates = reshape(copy(p), :, 1)
    tie(mk) = 1e-12 * abs(mk) # m's round-off
    k = 0
    while k < params.optimMaxiters
        mk = _heivM(s)
        cands = isnothing(s) ? Vector{Float64}[] : _heivCandidates(wf, s, Ū, δ)
        states = [_heivState(wf, cov, δ, c) for c in cands]
        ms = _heivM.(states)
        # a candidate outside the box is never a full step: the step towards it stops at the boundary
        αmax = [_boxStep(p, c - p, cons) for c in cands]
        inbox = [_heivM(st) for (st, α) in zip(states, αmax) if α >= 1]
        next, full = nothing, false
        if !isempty(inbox) && minimum(inbox) <= mk + tie(mk)
            # a full step; at the fixed point the candidate is p itself, or ties m to round-off
            i = argmin([α >= 1 ? mᵢ : Inf for (mᵢ, α) in zip(ms, αmax)])
            next, full = states[i], true
        else
            # towards each candidate in turn (lowest m first; on the boundary the best one may point out of the box)
            for i in sortperm(ms)
                isfinite(ms[i]) && αmax[i] > 0 || continue
                d = cands[i] - p
                for α in (αmax[i] < 1 ? (1.0, 0.5, 0.25, 0.125) : (0.5, 0.25, 0.125)) .* αmax[i]
                    pₜ = p + α*d
                    isnothing(cons) || (pₜ = clamp.(pₜ, first.(cons), last.(cons))) # round-off at the boundary
                    sₜ = _heivState(wf, cov, δ, pₜ)
                    _heivM(sₜ) < mk && (next = sₜ; break)
                end
                isnothing(next) || break
            end
        end
        if isnothing(next)
            alg.fallback == :none && return _solution(alg, p₀, p, k, iterates, :failed, start)
            left = params.optimTimelimit - (time() - start)
            left <= 0 && return _solution(alg, p₀, p, k, iterates, :timelimit, start)
            tr = TrustRegion(objective=:mahalanobis)(prob, p, _withBudget(params, params.optimMaxiters - k, left); kwargs...)
            return WENDySolution(tr.p̂, nothing, k + tr.iterations, hcat(iterates, tr.iterates[:, 2:end]), tr.retcode,
                time() - start, "HEIV+" * tr.alg)
        end
        k += 1
        Δ, Δm = norm(next.p - p), abs(next.m - mk)
        p, s = next.p, next
        iterates = hcat(iterates, p)
        if full && (Δ < params.optimReltol * norm(p) || Δ < params.optimAbstol)
            return _solution(alg, p₀, p, k, iterates, :success, start)
        end
        if full && Δm <= tie(mk)
            # m is flat to round-off here, but the eigenvector is only as accurate as m (about √eps relative to p★
            # in the badly informed directions): one Newton step on the exact ∇m and ∇²m finishes the job
            pₙ = _heivPolish(prob, p, s.m + tie(s.m), cons)
            if !isnothing(pₙ)
                k += 1
                p = pₙ
                iterates = hcat(iterates, p)
            end
            return _solution(alg, p₀, p, k, iterates, :success, start)
        end
        time() - start >= params.optimTimelimit && return _solution(alg, p₀, p, k, iterates, :timelimit, start)
    end
    _solution(alg, p₀, p, k, iterates, :maxiters, start)
end
## Levenberg-Marquardt for min ½‖r(p)‖² given r!(r, p), ∇r!(∇r, p) and the length of r.
## Gives (; p̂, iterations, iterates, retcode), the iterates being every point the residual was evaluated at.
function nonlinearLeastSquares(r!::Function, ∇r!::Function, n::Int, p₀::AbstractVector{<:Real}, params::WENDyParameters;
    reltol::Real=params.optimReltol, abstol::Real=params.optimAbstol, maxiters::Int=params.optimMaxiters,
    maxtime::Real=params.optimTimelimit, kwargs...
)
    iterates = zeros(length(p₀), 0) # p₀ is p or [p; u₀]: this solver is not tied to one problem
    function _r!(r, p, ::Any)
        iterates = hcat(iterates, p)
        r!(r, p)
        nothing
    end
    _∇r!(∇r, p, ::Any) = (∇r!(∇r, p); nothing)
    sol = solve_lsq(
        NonlinearLeastSquaresProblem(NonlinearFunction(_r!; jac=_∇r!, resid_prototype=zeros(n)), p₀),
        LevenbergMarquardt();
        abstol=abstol,
        reltol=reltol,
        maxiters=maxiters,
        maxtime=maxtime,
        verbose=false
    )
    (; p̂=sol.u, iterations=sol.stats.nsteps, iterates, retcode=_retcode(sol.retcode))
end
## weak form least squares: min ½‖r(p)‖²
struct WLS<:AbstractWENDySolver end
function (alg::WLS)(prob::WENDyProblem, p₀::AbstractVector{<:Real}, params::WENDyParameters; kwargs...)
    start = time()
    out = nonlinearLeastSquares(
        (r, p) -> weakResidual!(r, prob, p), (∇r, p) -> weakJacobian!(∇r, prob, p), prob.dims.KD, p₀, params
    )
    _solution(alg, p₀, out.p̂, out.iterations, out.iterates, out.retcode, start)
end
## hybrid : MLE (trust region) -> output error least squares
"""
    HybridTrustRegionOELS(oe::OutputErrorProblem)

Solver for a WENDyProblem that first optimizes the weak form negative log-likelihood with the trust region solver, then
uses the result to initialize the output error least squares problem oe (see OutputErrorProblem).
"""
struct HybridTrustRegionOELS<:AbstractWENDySolver
    oe::OutputErrorProblem
end
function (alg::HybridTrustRegionOELS)(prob::WENDyProblem, p₀::AbstractVector{<:Real}, params::WENDyParameters; kwargs...)
    start = time()
    wendy = TrustRegion()(prob, p₀, params)
    oe = solve(alg.oe, wendy.p̂, params)
    # the output error iterates start where the trust region ended
    WENDySolution(oe.p̂, oe.û₀, wendy.iterations + oe.iterations, hcat(wendy.iterates, oe.iterates[:,2:end]),
        oe.retcode, time() - start, string(nameof(typeof(alg))))
end
"""
Solve the inverse problem for the unknown parameters
    solve(
        prob::WENDyProblem,
        p₀::AbstractVector{<:Real},
        params::WENDyParameters=WENDyParameters();
        alg::AbstractWENDySolver=TrustRegion(),
        kwargs...
    )

# Arguments
- prob::WENDyProblem : An instance of a WENDyProblem for the ODE that you wish to estimate parameters for
- p₀::AbstractVector{<:Real} : Inital guess for the parameters
- params::WENDyParameters : hyperparameters for the WENDy Algorithm
- alg::AbstractWENDySolver=TrustRegion() : (optional) Choice of solver
    - WLS : weak form least squares
    - IRLS : WENDy generalized least squares solver via iterative reweighted least squares
    - TrustRegion() : (default) optimize over the weak form negative log-likelihood with a trust region solver. This approximates the maximum likelhood estimator. Note: this is the only solver that will respect the constraints
    - TrustRegion(objective=:mahalanobis) : minimize the Mahalanobis distance m(p) = ½rᵀS⁻¹r instead (see m), with the same trust region solver and constraints
    - ARCqK() : optimize over the weak form negative log-likelihood with adaptive regularized cubics algorithm (ARCqK(objective=:mahalanobis) for m)
    - HEIV() : minimize the Mahalanobis distance m (as TrustRegion(objective=:mahalanobis)) by a safeguarded eigenvector fixed point iteration, for problems that are linear (or affine) in parameters; often several times faster
    - HybridTrustRegionOELS(oe) : hybrid solver that first optimizes with the trust region solver then passes the result as an intialization to the output error least squares problem oe (an OutputErrorProblem)
Returns a WENDySolution (the estimate p̂, iterations, iterates, retcode, time and the solver). For uncertainty
in the estimate see Ĉ, C_cons and C_∇²ℓ. For output error least squares on its own see OutputErrorProblem.
"""
function solve(prob::WENDyProblem, p₀::AbstractVector{<:Real}, params::WENDyParameters=WENDyParameters(); alg::AbstractWENDySolver=TrustRegion(), forceAlg::Bool=false, kwargs...)
    if !forceAlg
        maxSizeOfData = sqrt(maximum(prob.X.^2))
        minSig = minimum(prob.σ)
        if minSig/maxSizeOfData < 1e-8
            @info "Switching the Weak Form Least Squares Problem, Noise is considered negligible..."
            alg = WLS()
        end
    end
    alg(prob, p₀, params; kwargs... )
end
