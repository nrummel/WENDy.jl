## Shared setup for the bias-component checks (test/biasComponents.jl, test/biasMonteCarlo.jl): exact trajectories,
## fixed test functions from the noise-free data, and the numerical second-order term of a root.
using WENDy, LinearAlgebra, Random, Statistics, Logging, ForwardDiff
using WENDy: _biasScores, _biasRoot, _μ₂, getTestFunctionMatrices
using WENDy: biasDerivatives, biasComponents, biasJacobians, meanShiftBias, meanShiftExact, quadratureBias

biasDecay!(du, u, p, t) = (du[1] = -p[1]*u[1]; nothing)
biasLogistic!(du, u, p, t) = (du[1] = p[1]*u[1] - p[2]*u[1]^2; nothing)
# exact solutions, so the noise-free data has no ODE solver error
decayU(tt, p, u₀) = reshape(u₀ .* exp.(-p[1] .* tt), :, 1)
logisticU(tt, p, u₀) = (κ = p[1]/p[2]; reshape(κ ./ (1 .+ (κ/u₀ - 1) .* exp.(-p[1] .* tt)), :, 1))

"""A bias problem: noise-free data X*, test functions chosen once from X* (fixed across noise draws), true σ."""
function biasProblem(f!, Ufun, p★, u₀, tt, σ; params=WENDyParameters(Kmax=25))
    X★ = Ufun(tt, p★, u₀)
    Φ, Φ̇ = with_logger(NullLogger()) do
        getTestFunctionMatrices(tt, X★, params)
    end
    D, J = size(X★, 2), length(p★)
    bd = biasDerivatives(f!, D, J)
    r★ = WENDy._denseWeak(bd, tt, X★, Φ, Φ̇, p★).r # integration error: r(p*;X*) ≠ 0
    (; bd, tt, X★, Φ, Φ̇, σ=fill(float(σ), D), p★=float.(p★), D, J, r★)
end

"""
The scores of the three estimators at data X★ + E, for a variant: :wendy (as WENDy), :split (S from the noise-free data,
removes β_S) or :heat (r - μ₂(p) at the noise-free data, removes β_h). With exact = true the residual is
r(p;X) - r(p*;X*), so p* is the noise-free root as the theory assumes (no integration error).
"""
function scoreFun(bp, E, est::Symbol; variant::Symbol=:wendy, exact::Bool=true)
    X = bp.X★ + E
    XS = variant == :split ? bp.X★ : X
    μ = variant == :heat ? (p -> _μ₂(bp.bd, bp.tt, bp.X★, bp.Φ, bp.σ, p)) : nothing
    r₀ = exact ? bp.r★ : nothing
    p -> getfield(_biasScores(bp.bd, bp.tt, X, bp.Φ, bp.Φ̇, bp.σ, p; XS, μ, r₀), est)
end
rootAt(bp, E, est; variant=:wendy, p₀=bp.p★, exact=true) = _biasRoot(scoreFun(bp, E, est; variant, exact), p₀)

"""
δ₂ at the noise direction E, numerically: the root p̂(t) at data X★ + tE is p₀ + tδ₁ + t²δ₂ + ⋯, so
δ₂ ≈ (p̂(h) + p̂(-h) - 2p̂(0))/(2h²), Richardson-extrapolated over h and h/2 (h is relative to E, so
h = 0.1 for E ~ σ: much smaller steps lose digits to the root's roundoff). Also returns δ₁ ≈ (p̂(h) - p̂(-h))/(2h).
p̂(0) is the noise-free root (≈ p*, up to the integration error of the weak form).
"""
function δ₁δ₂(bp, E, est; variant=:wendy, h=0.1, p̂₀=rootAt(bp, 0E, est; variant)[1], richardson=true)
    d(h) = begin
        p₊, ok₊ = rootAt(bp, h*E, est; variant, p₀=p̂₀)
        p₋, ok₋ = rootAt(bp, -h*E, est; variant, p₀=p̂₀)
        (ok₊ && ok₋) || error("root failed at h = $h")
        (p₊ - p₋)/(2h), (p₊ + p₋ - 2p̂₀)/(2h^2)
    end
    richardson || return d(h)
    (a₁, a₂), (b₁, b₂) = d(h), d(h/2)
    (4b₁ - a₁)/3, (4b₂ - a₂)/3
end

"""
E[δ₂] exactly (up to the finite differences): δ₂ is a quadratic form in ε and Σ_ε is diagonal, so
E[δ₂(ε)] = ∑_b σ_b² δ₂(e_b), one numerical δ₂ per data entry b = (m,d).
"""
function meanδ₂(bp, est; variant=:wendy)
    Mp1, D = size(bp.X★)
    p̂₀ = rootAt(bp, zero(bp.X★), est; variant)[1]
    s = zeros(bp.J)
    for d in 1:D, m in 1:Mp1
        E = zero(bp.X★); E[m,d] = bp.σ[d]
        s += δ₁δ₂(bp, E, est; variant, p̂₀)[2]
    end
    s, p̂₀
end

"""
E[ψ₂], the mean of the degree-2 part of a score at p (exact up to finite differences, as in meanδ₂), and the score
at the noise-free data.
"""
function meanψ₂(bp, est; variant=:wendy, p=bp.p★, h=0.1)
    Mp1, D = size(bp.X★)
    ψ(E) = scoreFun(bp, E, est; variant)(p)
    ψ₀ = ψ(zero(bp.X★))
    s = zeros(bp.J)
    for d in 1:D, m in 1:Mp1
        E = zero(bp.X★); E[m,d] = bp.σ[d]
        a, b = ((ψ(t*E) + ψ(-t*E) - 2ψ₀)/(2t^2) for t in (h, h/2))
        s += (4b - a)/3
    end
    s, ψ₀
end
