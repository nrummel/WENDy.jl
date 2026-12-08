## Second-order bias of the three weak-form estimators, by source (prototype, dense matrices)
##
## For e ∈ {IRLS, m (Mahalanobis), MLE}, with "bias" the truncated expectation E[(p̂ₑ - p*)1_Ω] (school notes
## "Bias Decomposition of Weak-Form Estimators", from Proposition 1 of "Joint Mean-Covariance Estimation in the Weak
## Likelihood"):
##     bias(p̂ₑ) = β_h + β_χᵉ + β_S + β_n + O(σ⁴)
##     β_h  = -H⁻¹GᵀS⁻¹μ₂                         mean of the residual (f instead of the heat-corrected h)
##     β_χᵉ = 0 (m), -H⁻¹χ (MLE), -H⁻¹(χ - Y) (IRLS)  ∂ⱼr shares its noise with r (errors in variables)
##     β_S  = -H⁻¹ζ                               S(p;U) is built from the same data as r
##     β_n  = -H⁻¹(E[J̃₁δ₁] + ½K₀ᵐ:H⁻¹)            the delta-method terms (nonlinearity in p and U)
## Every expectation over ε ~ N(0, Σ ⊗ I_{Mp1}) is a closed-form trace; nothing here is Monte Carlo.
##
## Notation of the notes, which differs from the rest of WENDy.jl in one place: L = ∇_U r has NO noise scale (the
## code's L(p) is L diag(σ)), and S = LΣ_εLᵀ with no regularization δ. Rows α = (k,d) (k fastest), data columns
## b = (m,d′) (time fastest), as everywhere in WENDy.jl. With F[d,m] = f_d(xₘ, p, tₘ):
##     r[(k,d)]            = ∑ₘ Φ[k,m] f_d(xₘ) + ∑ₘ Φ̇[k,m] X[m,d]
##     L[(k,d),(m,d′)]     = Φ[k,m] ∂_{d′}f_d(xₘ) + Φ̇[k,m] δ_{dd′}          ∂ⱼL = Φ ∘ ∂ⱼ∇ₓf
##     G[(k,d),j]          = ∑ₘ Φ[k,m] ∂ⱼf_d(xₘ)                            g_ji = ∑ₘ Φ[k,m] ∂ᵢ∂ⱼf_d(xₘ)
##     Q_(k,d)             = blockdiag_m(Φ[k,m] ∇²ₓf_d(xₘ))                 (∇²_U r_α, block diagonal in time)
## Everything is evaluated at one point (p, X): the truth (p*, X*) for what the theory predicts, or (p̂, X) with the
## estimated σ for a plug-in correction.
##
## Cost (dense): L and the J matrices ∂ⱼL are KD × Mp1·D (J+1 of them), S, ∂ⱼS and Aⱼ are KD × KD (2J+1 of them),
## and ζ needs PL (KD × Mp1·D) and the D × D time blocks of Σ_εLᵀPL. Time O(J·KD²·Mp1·D), memory O(J·KD·Mp1·D):
## 0.4 s and 0.2 GiB for Goodwin (D = 3, J = 8) at Mp1 = 801, KD = 300.
## A production version would take ∂ⱼL, Q and s₁ through Φ and the per-time factors (section 2 of
## wendyWeakLikelihood.jl): ∂ⱼS as in _∂L_Mᵀ!, χ as ∇logdet, Y from the Cⱼ of _halfTrS⁻¹∂S², ζ from the time blocks
## of Σ_εLᵀPL, which are _ΦᵀM-type contractions of S⁻¹E (E = Φ ⊗ I_D) with the D × D factors.

"""
    BiasDerivatives

The rhs f!(du, x, p, t) (as the weak form uses it, so log-transformed for LogNormal noise) and the derivatives the bias
components need, each built symbolically (`_build`, cse=true): ∇ₓf, ∇ₚf, ∇ₚ∇ₓf (as in the weak form) and ∇²ₓf, ∇²ₚf
(only here). Build it once with `biasDerivatives(f!, D, J)` or `biasDerivatives(prob)`.
"""
struct BiasDerivatives
    D::Int
    J::Int
    f!::Function
    ∇ₓf!::Function   # D × D:     [d,d′]     = ∂_{x_d′} f_d
    ∇ₚf!::Function   # D × J:     [d,j]      = ∂ⱼ f_d
    ∇ₚ∇ₓf!::Function # D × D × J: [d,d′,j]   = ∂ⱼ∂_{x_d′} f_d
    ∇²ₓf!::Function  # D × D × D: [d,d′,d″]  = ∂_{x_d″}∂_{x_d′} f_d
    ∇²ₚf!::Function  # D × J × J: [d,j,i]    = ∂ᵢ∂ⱼ f_d
    ∇²ₚψ!::Function  # p-hessian of ψ = ⟨a, f⟩ + ⟨Ω, ∇ₓf⟩ (upper triangle, see _get∇²ₚψ): the analytic score jacobians
    ∇²ₚψidx::Vector{Int}
end
biasDerivatives(f!::Function, D::Int, J::Int) = BiasDerivatives(D, J, f!, _get∇ₓf(f!, D, J), _get∇ₚf(f!, D, J),
    _get∇ₚ∇ₓf(f!, D, J), _get∇²ₓf(f!, D, J), _get∇²ₚf(f!, D, J), _get∇²ₚψ(f!, D, J)...)
biasDerivatives(prob::WENDyProblem) = biasDerivatives(prob.ws.wform.f!, prob.dims.D, prob.dims.J)

## Σ_ε = Σ ⊗ I_{Mp1} as its diagonal (time fastest), from the noise standard deviations σ (D)
_Σε(σ::AbstractVector{<:Real}, Mp1::Int) = vec(repeat(reshape(σ .^ 2, 1, :), Mp1))

"""
Dense weak form at (p, X), generic in the element type (ForwardDiff): r (KD), G (KD × J), L (KD × Mp1D, no noise
scale) and ∂L (KD × Mp1D × J). With `second=true` also g₂[(k,d),j,i] = ∂ᵢ∂ⱼr and the state hessians
Fxx[d,d′,d″,m] = ∂_{d″}∂_{d′}f_d(xₘ) (Q_(k,d) = blockdiag_m(Φ[k,m] Fxx[d,:,:,m])).
"""
function _denseWeak(bd::BiasDerivatives, tt::AbstractVector, X::AbstractMatrix, Φ::AbstractMatrix, Φ̇::AbstractMatrix,
    p::AbstractVector; second::Bool=false)
    (; D, J) = bd
    K, Mp1 = size(Φ)
    T = promote_type(eltype(p), eltype(X), Float64)
    F = _atEachTime!(zeros(T, D, Mp1), bd.f!, X, p, tt, Mp1)
    Fx = _atEachTime!(zeros(T, D, D, Mp1), bd.∇ₓf!, X, p, tt, Mp1)
    Fp = _atEachTime!(zeros(T, D, J, Mp1), bd.∇ₚf!, X, p, tt, Mp1)
    Fpx = _atEachTime!(zeros(T, D, D, J, Mp1), bd.∇ₚ∇ₓf!, X, p, tt, Mp1)
    r = vec(Φ * permutedims(F)) + vec(Φ̇ * X)
    @tullio G[k,d,j] := Φ[k,m] * Fp[d,j,m]
    L = zeros(T, K, D, Mp1, D)
    for d in 1:D
        L[:,d,:,d] .= Φ̇
    end
    @tullio L[k,d,m,d1] += Φ[k,m] * Fx[d,d1,m]
    @tullio ∂L[k,d,m,d1,j] := Φ[k,m] * Fpx[d,d1,j,m]
    out = (; r, G=reshape(G, K*D, J), L=reshape(L, K*D, Mp1*D), ∂L=reshape(∂L, K*D, Mp1*D, J))
    second || return out
    Fpp = _atEachTime!(zeros(T, D, J, J, Mp1), bd.∇²ₚf!, X, p, tt, Mp1)
    Fxx = _atEachTime!(zeros(T, D, D, D, Mp1), bd.∇²ₓf!, X, p, tt, Mp1)
    @tullio g₂[k,d,j,i] := Φ[k,m] * Fpp[d,j,i,m]
    (; out..., g₂=reshape(g₂, K*D, J, J), Fxx)
end

"""
μ₂ = ½(tr(Q_α Σ_ε))_α (KD), the second-order mean of the weak residual at (p, X):
μ₂[(k,d)] = ½∑ₘ Φ[k,m] ∑_{d′} σ²_{d′} ∂²_{d′d′}f_d(xₘ). Generic in p.
"""
function _μ₂(bd::BiasDerivatives, tt::AbstractVector, X::AbstractMatrix, Φ::AbstractMatrix, σ::AbstractVector, p::AbstractVector)
    (; D) = bd
    K, Mp1 = size(Φ)
    T = promote_type(eltype(p), eltype(X), Float64)
    Fxx = _atEachTime!(zeros(T, D, D, D, Mp1), bd.∇²ₓf!, X, p, tt, Mp1)
    σ² = σ .^ 2
    @tullio trΣ[d,m] := Fxx[d,d1,d1,m] * σ²[d1]
    vec(Φ * permutedims(trΣ)) ./ 2
end

"""
    biasComponents(bd::BiasDerivatives, tt, X, Φ, Φ̇, σ, p)
    biasComponents(prob::WENDyProblem, p; X=prob.X, σ=prob.σ, bd=biasDerivatives(prob))

The second-order bias components of the three weak-form estimators at (p, X) with noise standard deviations σ (D):
at the truth (p*, X*, σ*) they are the theory's prediction of E[(p̂ - p*)1_Ω], at (p̂, X, σ̂) a plug-in estimate.
Returns a NamedTuple with
- `m`, `MLE`, `IRLS`: each a NamedTuple (β_h, β_χ, β_S, β_n, total), vectors in ℝᴶ;
- `Hinv` = H⁻¹ = (GᵀS⁻¹G)⁻¹ and `sd` = √diag(H⁻¹), the first-order covariance and standard deviation, for scale;
- `parts`: the score-level quantities μ₂ (KD), χ, Y, ζ, B = GᵀS⁻¹μ₂ + Z, Z, E[J̃₁δ₁], ½K₀ᵐ:H⁻¹ (J each), from which
  Proposition 1 (i) predicts the mean scores at p*: IRLS B + χ, m B, MLE B + χ.
X is the (transformed) data the weak form sees, so log U for LogNormal noise. S has no regularization here.
"""
function biasComponents(bd::BiasDerivatives, tt::AbstractVector{<:Real}, X::AbstractMatrix{<:Real}, Φ::AbstractMatrix{<:Real},
    Φ̇::AbstractMatrix{<:Real}, σ::AbstractVector{<:Real}, p::AbstractVector{<:Real})
    (; D, J) = bd
    K, Mp1 = size(Φ)
    KD, n = K*D, Mp1*D
    w = _denseWeak(bd, tt, X, Φ, Φ̇, p; second=true)
    (; G, L, ∂L, g₂, Fxx) = w
    sε = _Σε(σ, Mp1)
    LΣ = L .* sε'                              # LΣ_ε
    Sf = cholesky(Symmetric(LΣ * L'))
    S⁻¹G = Sf \ G
    H = Symmetric(G' * S⁻¹G)
    Hinv = Matrix(inv(H))
    GHinv = G * Hinv
    S⁻¹LΣ = Sf \ LΣ
    ## ∂ⱼS = ∂ⱼLΣ_εLᵀ + LΣ_ε∂ⱼLᵀ, Aⱼ = S⁻¹∂ⱼS S⁻¹, χⱼ = tr(∂ⱼLᵀS⁻¹LΣ_ε), Yⱼ = ½tr(GᵀAⱼGH⁻¹)
    A = Array{Float64}(undef, KD, KD, J)
    χ, Y = zeros(J), zeros(J)
    for j in 1:J
        ∂Lⱼ = view(∂L,:,:,j)
        N = ∂Lⱼ * LΣ'
        A[:,:,j] = Sf \ ((Sf \ (N + N'))')
        χ[j] = dot(S⁻¹LΣ, ∂Lⱼ)
        Y[j] = tr(G' * view(A,:,:,j) * GHinv) / 2
    end
    ## β_h: the mean of the residual
    μ₂ = _μ₂(bd, tt, X, Φ, σ, p)
    GᵀS⁻¹μ₂ = S⁻¹G' * μ₂
    ## β_S: ζⱼ = -E[gⱼᵀS⁻¹s₁(ε)PLε] = -∑_b σ²_b [(Q_b aⱼ)·(PL)[:,b] + vⱼ·(Q_b c_b)], where Q_b = ∂Q[ε]/∂ε_b (KD × n,
    ## (Q_b x)_α = (Q_α x)_b), vⱼ = S⁻¹gⱼ, aⱼ = Σ_εLᵀvⱼ and c_b = (Σ_εLᵀPL)[:,b]; for b = (m,d″) only time m enters:
    ##     (Q_b x)[(k,d)] = Φ[k,m] ∑_{d′} Fxx[d,d′,d″,m] x[(m,d′)]
    S⁻¹L = Sf \ L
    PL = S⁻¹L - S⁻¹G * (Hinv * (S⁻¹G' * L))      # P = S⁻¹ - S⁻¹GH⁻¹GᵀS⁻¹
    L4, PL4, S⁻¹L4 = (reshape(M, K, D, Mp1, D) for M in (L, PL, S⁻¹L))
    sε2 = reshape(sε, Mp1, D)
    # the time-diagonal D × D blocks of Σ_εLᵀPL and Σ_εLᵀS⁻¹L, the only ones used: C[m,d′,d″] = (Σ_εLᵀPL)[(m,d′),(m,d″)]
    @tullio C[m,d1,d2] := sε2[m,d1] * L4[k,d,m,d1] * PL4[k,d,m,d2]
    @tullio CZ[m,d1,d2] := sε2[m,d1] * L4[k,d,m,d1] * S⁻¹L4[k,d,m,d2]
    ζ, Z = zeros(J), zeros(J)
    for j in 1:J
        v = reshape(view(S⁻¹G,:,j), K, D)
        a = reshape(LΣ' * view(S⁻¹G,:,j), Mp1, D)
        @tullio t1 := PL4[k,d,m,d2] * Φ[k,m] * Fxx[d,d1,d2,m] * a[m,d1] * sε2[m,d2]
        @tullio vΦ[m,d] := v[k,d] * Φ[k,m]
        @tullio t2 := vΦ[m,d] * Fxx[d,d1,d2,m] * C[m,d1,d2] * sε2[m,d2]
        ζ[j] = -(t1 + t2)
        # Z alone (P replaced by S⁻¹): B = GᵀS⁻¹μ₂ + Z is Proposition 1's score term
        @tullio z1 := S⁻¹L4[k,d,m,d2] * Φ[k,m] * Fxx[d,d1,d2,m] * a[m,d1] * sε2[m,d2]
        @tullio z2 := vΦ[m,d] * Fxx[d,d1,d2,m] * CZ[m,d1,d2] * sε2[m,d2]
        Z[j] = -(z1 + z2)
    end
    ## β_n: E[J̃₁δ₁] and ½K₀ᵐ:H⁻¹, with (J̃₁)ⱼᵢ = vⱼᵢᵀε and δ₁ = -H⁻¹GᵀS⁻¹Lε, so
    ## E[J̃₁δ₁]ⱼ = -∑ᵢ vⱼᵢᵀWᵢ with W = Σ_εLᵀS⁻¹GH⁻¹ (and LW = GH⁻¹):
    ##     vⱼᵢᵀWᵢ = gⱼᵢᵀS⁻¹(GH⁻¹)ᵢ + gᵢᵀS⁻¹∂ⱼLWᵢ + gⱼᵀS⁻¹∂ᵢLWᵢ - gⱼᵀAᵢ(GH⁻¹)ᵢ - gᵢᵀAⱼ(GH⁻¹)ᵢ
    ##     (K₀ᵐ)ⱼᵢₗ = gⱼᵢᵀS⁻¹gₗ + gⱼₗᵀS⁻¹gᵢ + gⱼᵀS⁻¹gᵢₗ - gⱼᵀAᵢgₗ - gⱼᵀAₗgᵢ - gᵢᵀAⱼgₗ
    W = LΣ' * S⁻¹G * Hinv
    ∂LW = [view(∂L,:,:,j) * view(W,:,i) for j in 1:J, i in 1:J] # ∂ⱼL Wᵢ
    AG = [view(A,:,:,i) * view(G,:,l) for i in 1:J, l in 1:J]  # Aᵢgₗ
    EJδ, KH = zeros(J), zeros(J)
    for j in 1:J
        for i in 1:J
            EJδ[j] -= dot(view(g₂,:,j,i), view(S⁻¹G,:,:) * Hinv[:,i]) + dot(view(S⁻¹G,:,i), ∂LW[j,i]) +
                      dot(view(S⁻¹G,:,j), ∂LW[i,i]) - dot(view(G,:,j), view(A,:,:,i) * view(GHinv,:,i)) -
                      dot(view(G,:,i), view(A,:,:,j) * view(GHinv,:,i))
            for l in 1:J
                K₀ = dot(view(g₂,:,j,i), view(S⁻¹G,:,l)) + dot(view(g₂,:,j,l), view(S⁻¹G,:,i)) +
                     dot(view(S⁻¹G,:,j), view(g₂,:,i,l)) - dot(view(G,:,j), AG[i,l]) - dot(view(G,:,j), AG[l,i]) -
                     dot(view(G,:,i), AG[j,l])
                KH[j] += K₀ * Hinv[i,l] / 2
            end
        end
    end
    β_h = -Hinv * GᵀS⁻¹μ₂
    β_S = -Hinv * ζ
    β_n = -Hinv * (EJδ + KH)
    β_χ = (m=zeros(J), MLE=-Hinv * χ, IRLS=-Hinv * (χ - Y))
    est(e) = (; β_h, β_χ=β_χ[e], β_S, β_n, total=β_h + β_χ[e] + β_S + β_n)
    (; m=est(:m), MLE=est(:MLE), IRLS=est(:IRLS), Hinv, sd=sqrt.(diag(Hinv)),
       parts=(; μ₂, χ, Y, ζ, Z, B=GᵀS⁻¹μ₂ + Z, EJδ, KH))
end
biasComponents(prob::WENDyProblem, p::AbstractVector{<:Real}; X::AbstractMatrix{<:Real}=prob.X,
    σ::AbstractVector{<:Real}=prob.σ, bd::BiasDerivatives=biasDerivatives(prob)) =
    biasComponents(bd, prob.tt, X, prob.Φ, prob.Φ̇, σ, p)

## Reference estimating equations (dense, generic in p for ForwardDiff), for checking the bias components:
##     IRLS: ψⱼ = ∂ⱼrᵀS⁻¹r,   m: ψⱼ - ½rᵀS⁻¹∂ⱼSS⁻¹r,   MLE: m + ½tr(S⁻¹∂ⱼS)
## with S = LΣ_εLᵀ (no regularization). The residual is taken at X; S at XS (XS = X is WENDy, a fixed XS independent
## of the noise is the "split" weight that removes β_S); μ, if given, is subtracted from r (μ = μ₂(p) at the true data
## removes β_h), and so is a constant r₀ (r₀ = r(p*;X*) removes the integration error, which the theory leaves out).
## The MLE score is ∇ℓ of WENDy.jl with diagReg = 0.
"""
    _biasScores(bd, tt, X, Φ, Φ̇, σ, p; XS=X, ttS=tt, ΦS=Φ, Φ̇S=Φ̇, bdS=bd, μ=nothing, r₀=nothing)

The three estimating equations (IRLS, m, MLE) at p as a NamedTuple of J-vectors (see the comment above). S is built
from (bdS, ttS, XS, ΦS, Φ̇S), by default the residual's own: another grid gives the split estimators (r from one half
of the data, S from the other, both with the same K test functions sampled on their own grid).
"""
function _biasScores(bd::BiasDerivatives, tt::AbstractVector, X::AbstractMatrix, Φ::AbstractMatrix, Φ̇::AbstractMatrix,
    σ::AbstractVector, p::AbstractVector; XS::AbstractMatrix=X, ttS::AbstractVector=tt, ΦS::AbstractMatrix=Φ,
    Φ̇S::AbstractMatrix=Φ̇, bdS::BiasDerivatives=bd, μ::Union{Nothing,Function}=nothing,
    r₀::Union{Nothing,AbstractVector}=nothing)
    (; J) = bd
    w = _denseWeak(bd, tt, X, Φ, Φ̇, p)
    wS = XS === X && ΦS === Φ && bdS === bd ? w : _denseWeak(bdS, ttS, XS, ΦS, Φ̇S, p)
    r = isnothing(μ) ? w.r : w.r - μ(p)
    isnothing(r₀) || (r = r - r₀)
    LΣ = wS.L .* _Σε(σ, size(ΦS, 2))'
    S = LΣ * wS.L'
    Sf = cholesky(Symmetric(S))
    y = Sf \ r
    S⁻¹LΣ = Sf \ LΣ
    ψI = w.G' * y
    LΣᵀy = LΣ' * y
    c = [dot(view(wS.∂L,:,:,j)' * y, LΣᵀy) for j in 1:J]   # ½yᵀ∂ⱼSy
    d = [dot(S⁻¹LΣ, view(wS.∂L,:,:,j)) for j in 1:J]       # ½tr(S⁻¹∂ⱼS)
    (IRLS=ψI, m=ψI - c, MLE=ψI - c + d)
end
"""
H = ∑ₘ ∇²ₚψ(xₘ, p, tₘ; aₘ, Ωₘ) (J × J, symmetric), the p-hessian of ψ = ⟨a, f⟩ + ⟨Ω, ∇ₓf⟩ summed over the rows of X:
a is Mp1 × D (aₘ = a[m,:]) and Ω is D × D × Mp1 (Ωₘ = Ω[:,:,m], paired with ∇ₓf[d₂,d₁] = ∂_{x_d₁}f_d₂); either may be
nothing (zero). With a = ΦᵀY it is ∑ₖ yₖ∂²r_k, with Ωₘ = c·(...) it is ⟨∂²L, M⟩ (see _∂²ψ in wendyWeakLikelihood.jl).
"""
function _ψHessian(bd::BiasDerivatives, tt::AbstractVector, X::AbstractMatrix, p::AbstractVector,
    a::Union{Nothing,AbstractMatrix}, Ω::Union{Nothing,AbstractArray{<:Real,3}})
    (; D, J, ∇²ₚψ!, ∇²ₚψidx) = bd
    vals, H = zeros(length(∇²ₚψidx)), zeros(J, J)
    am, Ωm = zeros(D), zeros(D, D)
    for m in axes(X, 1)
        isnothing(a) || (am .= view(a, m, :))
        isnothing(Ω) || (Ωm .= view(Ω, :, :, m))
        @views ∇²ₚψ!(vals, X[m,:], p, tt[m], am, Ωm)
        for (k, l) in enumerate(∇²ₚψidx)
            H[l] += vals[k]
        end
    end
    H + triu(H, 1)'
end

"""
    _biasScoresJac(bd, tt, X, Φ, Φ̇, σ, p, e; XS=X, ttS=tt, ΦS=Φ, Φ̇S=Φ̇, bdS=bd, r₀=nothing)

Estimator e's score (e ∈ :IRLS, :m, :MLE, as `_biasScores`) and its analytic p-jacobian, `(ψ, jac)`. With y = S⁻¹r,
s = ΣLᵀy, bⱼ = ∂ⱼLᵀy and qⱼ = Gⱼ - ∂ⱼS y = Gⱼ - ∂ⱼL s - LΣbⱼ (S, L from the S data):
    IRLS: jac = ∑yₖ∂²rₖ + GᵀS⁻¹Q                       (not symmetric)
    m:    ∇²m = ∑yₖ∂²rₖ + QᵀS⁻¹Q - yᵀ∂²L s - bᵀΣb
    MLE:  ∇²ℓ = ∇²m + ⟨S⁻¹LΣ, ∂²L⟩ + ⟨Wᵢ, Wⱼ⟩ - ½⟨Cᵢ, Cⱼ⟩, Wᵢ = U⁻ᵀ∂ᵢLΣ^½, Cᵢ = U⁻ᵀ∂ᵢS U⁻¹ (S = UᵀU)
(the last two terms are ½tr(S⁻¹∂²ᵢⱼS)'s ∂L part and -½tr(S⁻¹∂ᵢS S⁻¹∂ⱼS)); the ∂²r and ∂²L terms through _ψHessian.
For m and MLE it is the hessian of the objective (m, ℓ), for IRLS the jacobian of its equation. Float64.
"""
function _biasScoresJac(bd::BiasDerivatives, tt::AbstractVector, X::AbstractMatrix, Φ::AbstractMatrix,
    Φ̇::AbstractMatrix, σ::AbstractVector, p::AbstractVector, e::Symbol; XS::AbstractMatrix=X,
    ttS::AbstractVector=tt, ΦS::AbstractMatrix=Φ, Φ̇S::AbstractMatrix=Φ̇, bdS::BiasDerivatives=bd,
    r₀::Union{Nothing,AbstractVector}=nothing)
    e in (:IRLS, :m, :MLE) || throw(ArgumentError("e must be :IRLS, :m or :MLE, got :$e"))
    (; D, J) = bd
    K = size(Φ, 1)
    MS = size(ΦS, 2)
    w = _denseWeak(bd, tt, X, Φ, Φ̇, p)
    wS = XS === X && ΦS === Φ && bdS === bd ? w : _denseWeak(bdS, ttS, XS, ΦS, Φ̇S, p)
    r = isnothing(r₀) ? w.r : w.r - r₀
    Σ = _Σε(σ, MS)
    L, B = wS.L, wS.∂L
    LΣ = L .* Σ'
    Sf = cholesky(Symmetric(LΣ * L'))
    y = Sf \ r
    ψI = w.G' * y
    Ha = _ψHessian(bd, tt, X, p, Φ' * reshape(y, K, D), nothing)            # ∑ₖ yₖ∂²rₖ
    s = LΣ' * y
    b = reshape(reshape(B, K*D, MS*D*J)' * y, MS*D, J)                     # bⱼ = ∂ⱼLᵀy
    Q = w.G - reduce(hcat, (view(B,:,:,j) * s for j in 1:J)) - LΣ * b
    S⁻¹Q = Sf \ Q
    e == :IRLS && return ψI, Ha + w.G' * S⁻¹Q
    ψm = ψI - b' * s
    uS, sR = ΦS' * reshape(y, K, D), reshape(s, MS, D)
    Ωc = [uS[m,d] * sR[m,d1] for d in 1:D, d1 in 1:D, m in 1:MS]
    Hm = Ha + Q' * S⁻¹Q - _ψHessian(bdS, ttS, XS, p, nothing, Ωc) - b' * (Σ .* b)
    Hm = (Hm + Hm') / 2
    e == :m && return ψm, Hm
    dims = WENDyDims(; D, J, Mp1=MS, K)
    V = Sf \ LΣ
    T = _ΦᵀM(ΦS, V, dims)                                                  # T[d₂,m,d₁]
    Hv = _ψHessian(bdS, ttS, XS, p, nothing, permutedims(T, (1, 3, 2)))     # ⟨S⁻¹LΣ, ∂²ᵢⱼL⟩
    Lt = Sf.L
    sqΣ = sqrt.(Σ)
    WB = Lt \ reshape(B .* reshape(sqΣ, 1, :, 1), K*D, MS*D*J)             # [W₁ ⋯ W_J], Wⱼ = U⁻ᵀ∂ⱼLΣ^½
    WL = Lt \ (L .* sqΣ')
    Wf = reshape(WB, K*D*MS*D, J)
    d = Wf' * vec(WL)                                                      # ½tr(S⁻¹∂ⱼS)
    C = [begin Wj = view(WB, :, (j-1)*MS*D+1:j*MS*D); P = Wj * WL'; P + P' end for j in 1:J]
    CC = [dot(C[i], C[j]) for i in 1:J, j in 1:J]
    Hl = Hm + Hv + Wf' * Wf - CC / 2
    ψm + d, (Hl + Hl') / 2
end
"""Central finite-difference jacobian of score at p (ψ = score(p) is not used; Float64, so the score runs on BLAS)."""
function _fdJacobian(score::Function, p::AbstractVector{<:Real})
    cols = map(eachindex(p)) do j
        h = 1e-5 * (1 + abs(p[j]))
        e = zeros(length(p)); e[j] = h
        (score(p + e) - score(p - e)) / (2h)
    end
    reduce(hcat, cols)
end

"""
    _biasRoot(score, p₀; jac=nothing, tol=1e-13, maxiters=50)

score(p) = 0 by Newton's method from p₀ with a finite-difference jacobian (Float64 scores, BLAS), kept as long as the
steps shrink by 5× or more (chord steps) and recomputed when they do not, with backtracking on ‖score‖. `jac`, if
given, is the first jacobian (e.g. from the noise-free problem). Converged when the step is below tol relative, or below 1e-11 relative and no
longer shrinking (the round-off floor of the score). Returns (p, converged).
"""
function _biasRoot(score::Function, p₀::AbstractVector{<:Real}; jac::Union{Nothing,AbstractMatrix}=nothing,
    tol::Real=1e-13, maxiters::Int=50)
    p = float.(collect(p₀))
    F = lu(isnothing(jac) ? _fdJacobian(score, p) : jac; check=false)
    fresh, nΔprev = isnothing(jac), Inf
    ψ = score(p)
    for _ in 1:maxiters
        all(isfinite, ψ) || return p, false
        issuccess(F) || return p, false
        Δ = F \ ψ
        # backtracking on ‖ψ‖: the scores can be strongly nonlinear along poorly identified directions
        t, q, ψq = 1.0, p - Δ, score(p - Δ)
        while !(all(isfinite, ψq) && norm(ψq) < norm(ψ)) && t > 1/64
            t /= 2
            q = p - t * Δ
            ψq = score(q)
        end
        if !(all(isfinite, ψq) && norm(ψq) <= norm(ψ))
            fresh && return p, norm(Δ) <= 1e-11 * (1 + norm(p))   # no descent even with a new jacobian
            F, fresh = lu(_fdJacobian(score, p); check=false), true
            continue
        end
        p, ψ = q, ψq
        nΔ = t * norm(Δ)
        nΔ <= tol * (1 + norm(p)) && return p, true
        (nΔ <= 1e-11 * (1 + norm(p)) && nΔ > nΔprev / 2) && return p, true
        if (nΔ > nΔprev / 5 || t < 1) && !fresh   # slow or damped chord: new jacobian
            F, fresh = lu(_fdJacobian(score, p); check=false), true
        else
            fresh = false
        end
        nΔprev = nΔ
    end
    p, false
end

"""
    _newtonRoot(score, scoreJac, p₀; tol=1e-13, maxiters=50, counts=nothing)

score(p) = 0 by Newton's method with a fresh analytic jacobian at every step: scoreJac(p) returns (ψ, jac) at p. A full
step costs one scoreJac evaluation (which also gives the next jacobian); when it does not reduce ‖ψ‖ the step is
halved, down to 1/64, with score alone, and scoreJac is evaluated once at the accepted point. Converged as _biasRoot
(step below tol relative, or below 1e-11 relative and no longer halving: the round-off floor of the score). A score
that throws PosDefException (S not positive definite far from the root) counts as a failed step. counts, a
Ref((score=0, jac=0)), is incremented if given. Returns (p, converged).
"""
function _newtonRoot(score::Function, scoreJac::Function, p₀::AbstractVector{<:Real}; tol::Real=1e-13,
    maxiters::Int=50, counts::Union{Nothing,Ref}=nothing)
    J = length(p₀)
    bad = (fill(NaN, J), fill(NaN, J, J))
    sj(q) = (isnothing(counts) || (counts[] = (; counts[]..., jac=counts[].jac + 1));
        try scoreJac(q) catch err; err isa PosDefException || rethrow(); bad end)
    sc(q) = (isnothing(counts) || (counts[] = (; counts[]..., score=counts[].score + 1));
        try score(q) catch err; err isa PosDefException || rethrow(); bad[1] end)
    ok(ψq, ψ) = all(isfinite, ψq) && norm(ψq) < norm(ψ)
    p = float.(collect(p₀))
    ψ, jac = sj(p)
    nΔprev = Inf
    for _ in 1:maxiters
        (all(isfinite, ψ) && all(isfinite, jac)) || return p, false
        F = lu(jac; check=false)
        issuccess(F) || return p, false
        Δ = F \ ψ
        t, q = 1.0, p - Δ
        ψq, jq = sj(q)
        if !ok(ψq, ψ)
            while t > 1/64
                t /= 2
                q = p - t * Δ
                ψq = sc(q)
                ok(ψq, ψ) && break
            end
            ok(ψq, ψ) || return p, norm(Δ) <= 1e-11 * (1 + norm(p))   # no descent: at the round-off floor or stuck
            ψq, jq = sj(q)
        end
        p, ψ, jac = q, ψq, jq
        nΔ = t * norm(Δ)
        nΔ <= tol * (1 + norm(p)) && return p, true
        (nΔ <= 1e-11 * (1 + norm(p)) && nΔ > nΔprev / 2) && return p, true
        nΔprev = nΔ
    end
    p, false
end

## ── Exact mean-shift bias and integration-error bias ────────────────────────────────────────────────────────────────
## β_h and the deterministic offset of the residual do not shrink with M; every other component carries a factor Δt.
## Both are computed here without the second-order expansion, from data and the true σ:
## - β_h (Lemma H of "Mean-Shift Bias with an Exact Heat Correction"): β_h := E[p̂_f - p̂_h], with p̂_h the same
##   estimator built with the heat-corrected drift h = exp(-½∇ₓᵀΣ∇ₓ)f (E h(U) = f(u*), so E r_h(p;U) = r_f(p;U*)).
##   One data set gives p̂_f(U) - p̂_h(U), an unbiased draw of β_h whose spread across noise draws is much smaller
##   than sd(p̂) (both roots move together). The second-order β_h of biasComponents is the fallback when h is not
##   available in closed form.
## - β_q ("Integration Error in the Weak Residual"): the quadrature residual e_q = r_f(p*;X*) is a deterministic
##   offset of E r (for f and for h alike: E r_h(p*;U) = e_q). β_q := p̂(X) - p̂(X; r - e_q), the root with the offset
##   minus the root without it, at the same data X.

"""
    meanShiftBias(bd, bdh, tt, U, Φ, Φ̇, σ, p₀; XS=U)

The mean-shift bias from one data set U: for each estimator (m, MLE, IRLS), the roots p̂_f (built with `bd`, the drift
f) and p̂_h (built with `bdh`, the heat-corrected drift h for the true σ: `biasDerivatives(h!, D, J)`) at the same
data and test functions, and β_h = p̂_f - p̂_h. Its mean over noise draws is β_h of Lemma H exactly (to all orders in
σ); a single draw is an unbiased estimate. p₀ starts the root of f; p̂_f starts the root of h. S is built from the
drift of each fit (as refitting with h does), at XS. The roots go by Newton with the analytic jacobian at every step
(`_biasScoresJac`); `jac` is accepted for compatibility and not used. Returns `(; m, MLE, IRLS)`, each
`(; β_h, p̂_f, p̂_h, converged)`.
"""
function meanShiftBias(bd::BiasDerivatives, bdh::BiasDerivatives, tt::AbstractVector, U::AbstractMatrix,
    Φ::AbstractMatrix, Φ̇::AbstractMatrix, σ::AbstractVector, p₀::AbstractVector; XS::AbstractMatrix=U,
    jac::Union{Nothing,NamedTuple}=nothing)
    one(e) = begin
        root(b, p) = _newtonRoot(q -> getfield(_biasScores(b, tt, U, Φ, Φ̇, σ, q; XS), e),
            q -> _biasScoresJac(b, tt, U, Φ, Φ̇, σ, q, e; XS), p)
        p̂_f, ok_f = root(bd, p₀)
        p̂_h, ok_h = root(bdh, p̂_f)
        (; β_h=p̂_f - p̂_h, p̂_f, p̂_h, converged=ok_f && ok_h)
    end
    (; m=one(:m), MLE=one(:MLE), IRLS=one(:IRLS))
end

"""
    quadratureBias(bd, tt, X★, Φ, Φ̇, σ, p★; X=X★, bdfit=bd, p₀=p★)

The bias from the integration (quadrature) error of the weak form. e_q = r_f(p★;X★) is computed with `bd` (the drift
f) at the noise-free data X★. For each estimator, with the fit built from `bdfit` (f, or the heat-corrected h) at data
X: β_q = p̂(X) - p̂(X; r - e_q), exact in e_q. At X = X★ with bdfit = f this is deterministic (and for m and IRLS
p̂(X★; r - e_q) = p★); pass a noisy X (with bdfit = h, the only consistent choice for h) to get it from data.
Also returns the linearization -H⁻¹GᵀS⁻¹e_q at (p★, X★) (the same for every estimator), e_q, and its Mahalanobis
size ‖e_q‖_{S⁻¹}, to compare with √(KD), the size of the noise part of r. The roots go by Newton with the analytic
jacobian at every step; `jac` is accepted for compatibility and not used.
Returns `(; m, MLE, IRLS, β_q_lin, e_q, size, N)`, each estimator `(; β_q, p̂, p̂₀, converged)`.
"""
function quadratureBias(bd::BiasDerivatives, tt::AbstractVector, X★::AbstractMatrix, Φ::AbstractMatrix,
    Φ̇::AbstractMatrix, σ::AbstractVector, p★::AbstractVector; X::AbstractMatrix=X★, bdfit::BiasDerivatives=bd,
    p₀::AbstractVector=p★, jac::Union{Nothing,NamedTuple}=nothing)
    Mp1 = size(Φ, 2)
    w = _denseWeak(bd, tt, X★, Φ, Φ̇, p★)
    e_q = w.r
    S = (w.L .* _Σε(σ, Mp1)') * w.L'
    Sf = cholesky(Symmetric(S))
    S⁻¹G = Sf \ w.G
    β_q_lin = -((w.G' * S⁻¹G) \ (S⁻¹G' * e_q))
    one(e) = begin
        root(p, r₀) = _newtonRoot(q -> getfield(_biasScores(bdfit, tt, X, Φ, Φ̇, σ, q; r₀), e),
            q -> _biasScoresJac(bdfit, tt, X, Φ, Φ̇, σ, q, e; r₀), p)
        p̂, ok = root(p₀, nothing)
        p̂₀, ok₀ = root(p̂, e_q)
        (; β_q=p̂ - p̂₀, p̂, p̂₀, converged=ok && ok₀)
    end
    (; m=one(:m), MLE=one(:MLE), IRLS=one(:IRLS), β_q_lin, e_q, size=sqrt(dot(e_q, Sf \ e_q)), N=length(e_q))
end

## ── β_h^exact: the deterministic mean-shift bias from the mean estimating equation ───────────────────────────────────
## The estimating equation with every data-dependent quantity replaced by its exact Gaussian mean over the noise at
## the truth X*: r̄ = E r(p;U), Ḡ = E ∂ₚr, S̄ = E S(p;U), ∂ⱼS̄ = E ∂ⱼS (no σ² expansion). Each is a sum over time
## points of a function of one uₘ, so its mean is a sum of per-time Gaussian expectations, here by tensor Gauss–Hermite
## quadrature (n nodes per noisy state; exact for polynomials of degree ≤ 2n - 1 in each state, and exponentially
## accurate for exp and trig drifts). Its root p̄ minus the noise-free root p̂(X*) of the same estimator is
##     β_h^exact = p̄ - p̂(X*),
## which captures the nonlinear response of the root to the mean shift μ and the shift of the mean S. Against
## β_h = E[p̂_f - p̂_h] the error is only from the noise fluctuations around these means interacting with μ: O(σ⁴Δt),
## so it vanishes with M (the linear -H⁻¹GᵀS⁻¹μ₂ and β_h(X*) = p̂_f(X*) - p̂_h(X*) are off by O(σ⁴) at every M).
## No heat-corrected h is needed: the h fit's mean equation has r̄_h = r_f(p;X*), and its root differs from p̂_f(X*) by
## O(σ⁴Δt) (MLE) or O(σ²e_q) (the integration error).

"""Gauss–Hermite nodes and weights for N(0, 1) (Golub–Welsch), n points."""
function _gaussHermite(n::Int)
    n == 1 && return [0.0], [1.0]
    E = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1)))
    E.values, E.vectors[1,:] .^ 2
end
"""Tensor Gauss–Hermite nodes (D-vectors) and weights for N(0, diag(σ²)); states with σ_d = 0 get the single node 0."""
function _gaussNodes(σ::AbstractVector{<:Real}, n::Int)
    rules = [iszero(s) ? ([0.0], [1.0]) : _gaussHermite(n) for s in σ]
    idx = CartesianIndices(Tuple(length(r[1]) for r in rules))
    nodes = [[σ[d] * rules[d][1][i[d]] for d in eachindex(σ)] for i in vec(idx)]
    weights = [prod(rules[d][2][i[d]] for d in eachindex(σ)) for i in vec(idx)]
    nodes, weights
end

"""
The Gauss–Hermite means at each time point that the mean weak form needs, over ε ~ N(0, diag(σ²)) independent in time
(n-point rule per noisy state; n = 1 is the noise-free X★), with A = ∇ₓf and ∂A = ∇ₚ∇ₓf:
EF = E f, EFp = E ∇ₚf, EA = E A, EAΣA = E[AΣAᵀ], E∂A = E ∂ⱼA, E∂AΣA = E[∂ⱼA Σ Aᵀ]. Generic in p (ForwardDiff).
"""
function _meanMoments(bd::BiasDerivatives, tt::AbstractVector, X★::AbstractMatrix, σ::AbstractVector,
    p::AbstractVector; n::Int=10)
    (; D, J) = bd
    Mp1 = size(X★, 1)
    T = promote_type(eltype(p), Float64)
    σ² = σ .^ 2
    EF, EFp = zeros(T, D, Mp1), zeros(T, D, J, Mp1)
    EA, EAΣA = zeros(T, D, D, Mp1), zeros(T, D, D, Mp1)
    E∂A, E∂AΣA = zeros(T, D, D, J, Mp1), zeros(T, D, D, J, Mp1)
    F, Fp = zeros(T, D, Mp1), zeros(T, D, J, Mp1)
    Fx, Fpx = zeros(T, D, D, Mp1), zeros(T, D, D, J, Mp1)
    for (ε, w) in zip(_gaussNodes(σ, n)...)
        Xq = X★ .+ ε'
        _atEachTime!(F, bd.f!, Xq, p, tt, Mp1)
        _atEachTime!(Fp, bd.∇ₚf!, Xq, p, tt, Mp1)
        _atEachTime!(Fx, bd.∇ₓf!, Xq, p, tt, Mp1)
        _atEachTime!(Fpx, bd.∇ₚ∇ₓf!, Xq, p, tt, Mp1)
        EF .+= w .* F
        EFp .+= w .* Fp
        EA .+= w .* Fx
        E∂A .+= w .* Fpx
        @tullio EAΣA[d,d2,m] += w * Fx[d,a,m] * σ²[a] * Fx[d2,a,m]
        @tullio E∂AΣA[d,d2,j,m] += w * Fpx[d,a,j,m] * σ²[a] * Fx[d2,a,m]
    end
    (; EF, EFp, EA, EAΣA, E∂A, E∂AΣA)
end

"""
The mean weak form at the truth: r̄ (KD), Ḡ (KD × J), S̄ (KD × KD) and P̄ (KD × KD × J, P̄ⱼ = E[∂ⱼL Σ_ε Lᵀ], so
∂ⱼS̄ = P̄ⱼ + P̄ⱼᵀ), each the exact mean over ε ~ N(0, diag(σ²)) independent in time, by n-point Gauss–Hermite
quadrature per noisy state (_meanMoments). n = 1 gives the values at X★ (no noise). Generic in p (ForwardDiff). Dense
(P̄ is KD × KD × J): the reference for _meanScores, which never forms P̄.
"""
function _meanWeak(bd::BiasDerivatives, tt::AbstractVector, X★::AbstractMatrix, Φ::AbstractMatrix, Φ̇::AbstractMatrix,
    σ::AbstractVector, p::AbstractVector; n::Int=10)
    (; D, J) = bd
    K, Mp1 = size(Φ)
    σ² = σ .^ 2
    (; EF, EFp, EA, EAΣA, E∂A, E∂AΣA) = _meanMoments(bd, tt, X★, σ, p; n)
    r = vec(Φ * permutedims(EF)) + vec(Φ̇ * X★)
    @tullio G[k,d,j] := Φ[k,m] * EFp[d,j,m]
    ## L_m = Φ[:,m] ⊗ A_m + Φ̇[:,m] ⊗ I (A = ∇ₓf), so E[L_m Σ L_mᵀ] needs only E[AΣAᵀ] and E[A] per time
    @tullio S[k,d,k2,d2] := Φ[k,m] * Φ[k2,m] * EAΣA[d,d2,m] + Φ[k,m] * Φ̇[k2,m] * EA[d,d2,m] * σ²[d2] +
        Φ̇[k,m] * Φ[k2,m] * σ²[d] * EA[d2,d,m]
    ΦΦ̇ = Φ̇ * Φ̇'
    for d in 1:D
        S[:,d,:,d] .+= σ²[d] .* ΦΦ̇
    end
    @tullio P[k,d,k2,d2,j] := Φ[k,m] * Φ[k2,m] * E∂AΣA[d,d2,j,m] + Φ[k,m] * Φ̇[k2,m] * E∂A[d,d2,j,m] * σ²[d2]
    (; r, G=reshape(G, K*D, J), S=reshape(S, K*D, K*D), P=reshape(P, K*D, K*D, J))
end

"""
S̄ of the mean weak form as the product of one KD × 2Mp1D factor (one syrk), from _meanMoments' a:
S̄ = L̄L̄ᵀ + L_V L_Vᵀ with L̄ = Φ ∘ (Āσ) + Φ̇ ⊗ diag(σ) (WENDy's L at Ā = E∇ₓf) and L_V = Φ ∘ R, RₘRₘᵀ = E[AΣAᵀ]ₘ - ĀₘΣĀₘᵀ
(positive semidefinite: the covariance of A over the noise; R from its eigendecomposition at each time). Float64.
"""
function _meanS(a, Φ::AbstractMatrix, Φ̇::AbstractMatrix, σ::AbstractVector, dims::WENDyDims)
    (; K, D, Mp1) = dims
    Aσ = a.EA .* reshape(σ, 1, D, 1)
    R = similar(Aσ)
    for m in 1:Mp1
        E = eigen(Symmetric(a.EAΣA[:,:,m] - Aσ[:,:,m] * Aσ[:,:,m]'))
        R[:,:,m] = E.vectors * Diagonal(sqrt.(max.(E.values, 0)))
    end
    L₀ = zeros(K, D, Mp1, D)
    for d in 1:D
        L₀[:,d,:,d] = σ[d] .* Φ̇
    end
    Lf = [_expand(Φ, Aσ, dims) + reshape(L₀, K*D, Mp1*D)  _expand(Φ, R, dims)]
    Symmetric(BLAS.syrk('U', 'N', 1.0, Lf))
end

"""
The three estimating equations (IRLS, m, MLE) of the mean weak form (see `_meanWeak`) at p, without forming S̄ by
contraction or P̄ at all (as in wendyWeakLikelihood.jl): S̄ from _meanS; with u = ΦᵀY, v = Φ̇ᵀY (Y = reshape(S̄⁻¹r̄, K, D)),
    ½yᵀ∂ⱼS̄y = yᵀP̄ⱼy = ∑ₘ uₘᵀ E[∂ⱼAΣAᵀ]ₘ uₘ + uₘᵀ E[∂ⱼA]ₘ diag(σ²) vₘ,
and ½tr(S̄⁻¹∂ⱼS̄) = tr(S̄⁻¹P̄ⱼ) from one solve Q = S̄⁻¹(Φ ⊗ I) shared by every j, contracted through _ΦᵀM with Φ and Φ̇.
Matches the dense form (_meanWeak) to round-off; 14× faster at Kaiser 513 (0.37 → 0.027 s per call, one thread).
Float64 p only (eigen, syrk); _meanWeak stays generic.
"""
function _meanScores(bd::BiasDerivatives, tt::AbstractVector, X★::AbstractMatrix, Φ::AbstractMatrix,
    Φ̇::AbstractMatrix, σ::AbstractVector, p::AbstractVector; n::Int=10)
    (; D, J) = bd
    K, Mp1 = size(Φ)
    dims = WENDyDims(; D, J, Mp1, K)
    σ² = σ .^ 2
    a = _meanMoments(bd, tt, X★, σ, p; n)
    E∂AΣA, E∂A = a.E∂AΣA, a.E∂A
    r = vec(Φ * permutedims(a.EF)) + vec(Φ̇ * X★)
    G = reshape(Φ * reshape(permutedims(a.EFp, (3, 1, 2)), Mp1, D*J), K*D, J)
    Sf = cholesky(_meanS(a, Φ, Φ̇, σ, dims))
    y = Sf \ r
    ψI = G' * y
    Y = reshape(y, K, D)
    u, v = Φ' * Y, Φ̇' * Y
    @tullio c[j] := u[m,d] * E∂AΣA[d,d2,j,m] * u[m,d2] + u[m,d] * E∂A[d,d2,j,m] * σ²[d2] * v[m,d2]
    Q = Sf \ _ΦI(Φ, dims)
    Zφ, Zφ̇ = _ΦᵀM(Φ, Q, dims), _ΦᵀM(Φ̇, Q, dims)
    @tullio t[j] := Zφ[d2,m,d] * E∂AΣA[d,d2,j,m] + Zφ̇[d2,m,d] * E∂A[d,d2,j,m] * σ²[d2]
    (IRLS=ψI, m=ψI - c, MLE=ψI - c + t)
end

"""
    _meanScoresJac(bd, tt, X★, Φ, Φ̇, σ, p, e; n=10)

Estimator e's mean score (as `_meanScores`) and its analytic p-jacobian, `(ψ, jac)`. With y = S̄⁻¹r̄, u = ΦᵀY, v = Φ̇ᵀY,
∂ᵢS̄ = P̄ᵢ + P̄ᵢᵀ and qᵢ = Ḡᵢ - ∂ᵢS̄ y (P̄ᵢy and P̄ᵢᵀy by small contractions and one product with Φ, Φ̇):
    IRLS: jac = E∑yₖ∂²rₖ + ḠᵀS̄⁻¹Q
    m:    jac = E∑yₖ∂²rₖ + QᵀS̄⁻¹Q - yᵀ(∂ᵢP̄ⱼ)y
    MLE:  m's + tr(S̄⁻¹∂ᵢP̄ⱼ) - tr(S̄⁻¹∂ᵢS̄ S̄⁻¹P̄ⱼ)
where ∂ᵢP̄ⱼ = E[∂²ᵢⱼA Σ Aᵀ + ∂ⱼA Σ ∂ᵢAᵀ] (Φ ⊗ Φ slot) + E[∂²ᵢⱼA] Σ (Φ ⊗ Φ̇ slot). The terms with ∂²A and ∂²f are
p-hessians of ψ = ⟨a, f⟩ + ⟨Ω, ∇ₓf⟩ at every Gauss–Hermite node, in a second pass over the nodes (a, Ω depend on y);
the last MLE term forms the P̄ᵢ (KD × KD, by BLAS products of Φ and Φ̇ for each pair of states). Float64.
"""
function _meanScoresJac(bd::BiasDerivatives, tt::AbstractVector, X★::AbstractMatrix, Φ::AbstractMatrix,
    Φ̇::AbstractMatrix, σ::AbstractVector, p::AbstractVector, e::Symbol; n::Int=10)
    e in (:IRLS, :m, :MLE) || throw(ArgumentError("e must be :IRLS, :m or :MLE, got :$e"))
    (; D, J) = bd
    K, Mp1 = size(Φ)
    dims = WENDyDims(; D, J, Mp1, K)
    σ² = σ .^ 2
    a = _meanMoments(bd, tt, X★, σ, p; n)
    E∂AΣA, E∂A = a.E∂AΣA, a.E∂A
    r = vec(Φ * permutedims(a.EF)) + vec(Φ̇ * X★)
    G = reshape(Φ * reshape(permutedims(a.EFp, (3, 1, 2)), Mp1, D*J), K*D, J)
    Sf = cholesky(_meanS(a, Φ, Φ̇, σ, dims))
    y = Sf \ r
    ψI = G' * y
    Y = reshape(y, K, D)
    u, v = Φ' * Y, Φ̇' * Y
    # P̄ᵢy and P̄ᵢᵀy for every i, then Q = Ḡ - (P̄ + P̄ᵀ)y
    @tullio Pu[m,d,i] := E∂AΣA[d,d2,i,m] * u[m,d2] + E∂A[d,d2,i,m] * σ²[d2] * v[m,d2]
    @tullio PTu1[m,d2,i] := E∂AΣA[d,d2,i,m] * u[m,d]
    @tullio PTu2[m,d2,i] := E∂A[d,d2,i,m] * u[m,d] * σ²[d2]
    Q = G - reshape(Φ * reshape(Pu + PTu1, Mp1, D*J) + Φ̇ * reshape(PTu2, Mp1, D*J), K*D, J)
    S⁻¹Q = Sf \ Q
    # the second pass over the nodes: the ∂²f, ∂²A and ∂ⱼA Σ ∂ᵢAᵀ terms
    mle = e == :MLE
    if mle
        Zq = Sf \ _ΦI(Φ, dims)
        K1, K2 = _ΦᵀM(Φ, Zq, dims), _ΦᵀM(Φ̇, Zq, dims)                        # K1[d₂,m,d] = (Φₘ⊗I)ᵀS̄⁻¹(Φₘ⊗I)
    end
    H = zeros(J, J)
    F, Fx, Fpx = zeros(D, Mp1), zeros(D, D, Mp1), zeros(D, D, J, Mp1)
    Ω = zeros(D, D, Mp1)
    for (ε, w) in zip(_gaussNodes(σ, n)...)
        Xq = X★ .+ ε'
        if e == :IRLS
            H .+= _ψHessian(bd, tt, Xq, p, w .* u, nothing)
            continue
        end
        _atEachTime!(Fx, bd.∇ₓf!, Xq, p, tt, Mp1)
        _atEachTime!(Fpx, bd.∇ₚ∇ₓf!, Xq, p, tt, Mp1)
        # m: -yᵀ(∂ᵢP̄ⱼ)y = -∑ ⟨Ωᶜ, ∂²A⟩ - (∂ⱼAᵀu)ᵀΣ(∂ᵢAᵀu), Ωᶜ[d,a] = u[d] σ²[a] ((Aᵀu)[a] + v[a])
        @tullio Atu[m,a2] := Fx[d,a2,m] * u[m,d]
        @tullio Ω[d,a2,m] = -w * u[m,d] * σ²[a2] * (Atu[m,a2] + v[m,a2])
        @tullio g[m,a2,j] := Fpx[d,a2,j,m] * u[m,d]
        @tullio H[j,i] += -w * g[m,a2,j] * σ²[a2] * g[m,a2,i]
        if mle
            # + tr(S̄⁻¹∂ᵢP̄ⱼ) = ∑ ⟨Ωᵗ, ∂²A⟩ + ∑ σ²[a] ∂ⱼA[:,a]ᵀ K1 ∂ᵢA[:,a], Ωᵗ[d,a] = σ²[a]((K1ᵀA)[d,a] + K2[a,m,d])
            @tullio Ω[d,a2,m] += w * σ²[a2] * (K1[d2,m,d] * Fx[d2,a2,m] + K2[a2,m,d])
            @tullio H[j,i] += w * Fpx[d,a2,j,m] * σ²[a2] * K1[d2,m,d] * Fpx[d2,a2,i,m]
        end
        H .+= _ψHessian(bd, tt, Xq, p, w .* u, Ω)
    end
    e == :IRLS && return ψI, H + G' * S⁻¹Q
    @tullio c[j] := u[m,d] * E∂AΣA[d,d2,j,m] * u[m,d2] + u[m,d] * E∂A[d,d2,j,m] * σ²[d2] * v[m,d2]
    Hm = H + Q' * S⁻¹Q
    e == :m && return ψI - c, Hm
    @tullio t[j] := K1[d2,m,d] * E∂AΣA[d,d2,j,m] + K2[d2,m,d] * E∂A[d,d2,j,m] * σ²[d2]
    # - tr(S̄⁻¹(P̄ᵢ + P̄ᵢᵀ) S̄⁻¹P̄ⱼ), with the P̄ᵢ formed (KD × KD)
    ΦΦ̇ = [Φ' ; Φ̇']
    N = map(1:J) do i
        P4 = zeros(K, D, K, D)
        for d in 1:D, d2 in 1:D
            P4[:,d,:,d2] = [Φ .* view(E∂AΣA, d, d2, i, :)'  Φ .* (σ²[d2] .* view(E∂A, d, d2, i, :))'] * ΦΦ̇
        end
        P = reshape(P4, K*D, K*D)
        (Sf \ P, Sf \ Matrix(P'))
    end
    TR = [dot((N[i][1] + N[i][2])', N[j][1]) for j in 1:J, i in 1:J]
    ψI - c + t, Hm - TR
end

"""
Root of score(p, s) = 0 at s = 1 by continuation in s from the root p₀ at s = 0 (Newton with the analytic jacobian
scoreJac(p, s) at each step; the steps in s are halved, down to 1/64, when Newton fails). Returns (p, converged).
"""
function _continuationRoot(score::Function, scoreJac::Function, p₀::AbstractVector{<:Real}; steps::Int=2,
    counts::Union{Nothing,Ref}=nothing)
    p, s = float.(collect(p₀)), 0.0
    Δs = 1.0 / steps
    while s < 1
        t = min(1.0, s + Δs)
        q, ok = _newtonRoot(x -> score(x, t), x -> scoreJac(x, t), p; counts)
        if ok
            p, s = q, t
        else
            Δs /= 2
            Δs < 1/64 && return p, false
        end
    end
    p, true
end

"""
    meanShiftExact(bd, tt, X★, Φ, Φ̇, σ, p★; bdh=nothing, n=10)

β_h^exact for each estimator (m, MLE, IRLS), deterministic: the root p̄_f of the estimating equation with r, ∂ₚr, S
and ∂ₚS replaced by their exact means over the noise at the noise-free data X★ (Gauss–Hermite with n nodes per noisy
state; exact for polynomial drifts when n ≥ (degree of (∇ₓf)² + 1)/2), minus the reference root p̄_h:
- with `bdh` (the heat-corrected drift for the true σ), p̄_h is the root of h's mean equation (r̄_h = r_f(p;X★), and
  h's own mean S̄_h). This is the deterministic counterpart of E[p̂_f - p̂_h]; the error is the interaction of the mean
  shift with the other bias sources, O(σ⁴Δt).
- without it, p̄_h is the noise-free root p̂(X★) of the same estimator: the same for m and IRLS up to the integration
  error, but for the MLE it leaves the change of the log-det term between S̄_h and S(X★), O(σ⁴ΔtN).
p̄_f goes by continuation in σ from the noise-free root, p̄_h by Newton from it, every Newton step with the analytic
jacobian (`_meanScoresJac`). `counts`, a Dict, receives the (score, jacobian) evaluations of each root, keyed
(estimator, :p̂₀ | :p̄_f | :p̄_h). Returns `(; m, MLE, IRLS)`, each `(; β_h_exact, p̄_f, p̄_h, p̂₀, converged)`.
"""
function meanShiftExact(bd::BiasDerivatives, tt::AbstractVector, X★::AbstractMatrix, Φ::AbstractMatrix,
    Φ̇::AbstractMatrix, σ::AbstractVector, p★::AbstractVector; bdh::Union{Nothing,BiasDerivatives}=nothing,
    n::Int=10, counts::Union{Nothing,Dict}=nothing)
    one(e) = begin
        sc(b, σs, nn) = p -> getfield(_meanScores(b, tt, X★, Φ, Φ̇, σs, p; n=nn), e)
        sj(b, σs, nn) = p -> _meanScoresJac(b, tt, X★, Φ, Φ̇, σs, p, e; n=nn)
        cnt(k) = isnothing(counts) ? nothing : (counts[(e, k)] = Ref((; score=0, jac=0)))
        p̂₀, ok₀ = _newtonRoot(sc(bd, σ, 1), sj(bd, σ, 1), p★; counts=cnt(:p̂₀))
        p̄_f, ok_f = _continuationRoot((p, s) -> sc(bd, s .* σ, n)(p), (p, s) -> sj(bd, s .* σ, n)(p), p̂₀;
            counts=cnt(:p̄_f))
        # h's mean equation has r̄_h = r_f(p;X★) at the full σ, so its root is close to p̂₀: plain Newton from there
        p̄_h, ok_h = isnothing(bdh) ? (p̂₀, true) : _newtonRoot(sc(bdh, σ, n), sj(bdh, σ, n), p̂₀; counts=cnt(:p̄_h))
        (; β_h_exact=p̄_f - p̄_h, p̄_f, p̄_h, p̂₀, converged=ok₀ && ok_f && ok_h)
    end
    (; m=one(:m), MLE=one(:MLE), IRLS=one(:IRLS))
end

"""
    biasJacobians(bd, tt, X★, Φ, Φ̇, σ, p★)

The analytic score jacobians of the three estimators (m, MLE, IRLS) at the noise-free data and p★ (`_biasScoresJac`).
meanShiftBias and quadratureBias no longer need them (their Newton steps take a fresh analytic jacobian).
"""
biasJacobians(bd::BiasDerivatives, tt::AbstractVector, X★::AbstractMatrix, Φ::AbstractMatrix, Φ̇::AbstractMatrix,
    σ::AbstractVector, p★::AbstractVector) =
    NamedTuple{(:m, :MLE, :IRLS)}(Tuple(_biasScoresJac(bd, tt, X★, Φ, Φ̇, σ, p★, e)[2] for e in (:m, :MLE, :IRLS)))
