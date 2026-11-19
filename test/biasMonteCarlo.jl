## Monte Carlo checks of the bias components (too slow for runtests.jl). Run from the WENDy.jl root:
##     julia --project=test test/biasMonteCarlo.jl [mc|K|M|all] [pairs]
## mc: logistic growth u' = p₁u - p₂u², p* = (1, 1), u₀ = 0.05, t ∈ [0, 10], Δt = 0.1, K = 25, additive noise σ.
##   For noise draws ±σz (antithetic, so the odd terms δ₁, δ₃ cancel exactly in each pair):
##   - the mean scores at p* against Proposition 1 (i): IRLS B + χ, m B, MLE B + χ (errors O(σ²) relative);
##   - the mean of the roots, (p̂(σz) + p̂(-σz))/2 - p*, against the predicted total β (errors O(σ⁴)), with the
##     control variate δ₂(σz) (numerical, per draw): mean[(p̂₊ + p̂₋)/2 - p̂₀ - δ₂] is the O(σ⁴) remainder alone.
##   The residual is r(p;X) - r(p*;X*) (no integration error), as in the theory.
## K: the size of every component at fixed σ and M as the number of test functions K grows (Δt = 0.05).
## M: the bias against M at fixed σ and time horizon (logistic, exact heat correction h = p₁u - p₂(u² - σ²), test
##   functions from the noise-free data at each M, Kmax = 25). The parts that do not shrink with M are computed from
##   each noisy data set with the true σ: β_h = p̂_f - p̂_h (meanShiftBias) and β_q, the integration-error bias of the
##   h fit (quadratureBias). What is left, bias(p̂_f) - β_h - β_q = bias(p̂_h) - β_q, should be β_χ + β_S + β_n
##   (biasComponents at the truth) and fall like Δt. The residual is r(p;X) as WENDy computes it (no r(p*;X*)).
include("biasSetup.jl")
using Printf

const MODE = get(ARGS, 1, "all")
const PAIRS = parse(Int, get(ARGS, 2, "1000"))
fmt(x) = join((@sprintf("% .3e", v) for v in x), " ")

function monteCarlo(; σs=(0.0025, 0.005, 0.01, 0.02, 0.04), pairs=PAIRS, seed=1)
    tt = collect(0:0.1:10)
    println("## Monte Carlo, logistic, $(pairs) antithetic pairs per σ")
    for σ in σs
        bp = biasProblem(biasLogistic!, logisticU, [1.0, 1.0], 0.05, tt, σ)
        bc = biasComponents(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
        rng = MersenneTwister(seed)
        Z = [randn(rng, size(bp.X★)) for _ in 1:pairs]
        println("σ = $σ (sd = $(fmt(bc.sd)))")
        for e in (:m, :MLE, :IRLS)
            pred = getfield(bc, e).total
            predψ = e == :m ? bc.parts.B : bc.parts.B + bc.parts.χ
            ψ₀ = scoreFun(bp, zero(bp.X★), e == :IRLS ? :IRLS : :m)(bp.p★) # the noise-free part (≈ 0)
            p̂₀ = rootAt(bp, zero(bp.X★), e)[1]
            Eδ₂ = meanδ₂(bp, e)[1]
            A, R, Ψ = Vector{Float64}[], Vector{Float64}[], Vector{Float64}[]
            fails = 0
            t = @elapsed for z in Z
                E = σ * z
                (p₊, ok₊), (p₋, ok₋) = rootAt(bp, E, e), rootAt(bp, -E, e)
                ψ̄ = (scoreFun(bp, E, e)(bp.p★) + scoreFun(bp, -E, e)(bp.p★))/2 - ψ₀
                good = ok₊ && ok₋ && norm(p₊ - bp.p★) < 0.5 && norm(p₋ - bp.p★) < 0.5
                good || (fails += 1; continue)
                δ₂ = δ₁δ₂(bp, E, e; p̂₀)[2]
                a = (p₊ + p₋)/2 - bp.p★
                push!(A, a); push!(R, a - (p̂₀ - bp.p★) - δ₂); push!(Ψ, ψ̄)
            end
            n = length(A)
            m(v) = mean(v); se(v) = std(v)/sqrt(length(v))
            println("  $e ($(fails) failed pairs, $(round(t, digits=1)) s)")
            println("    mean score - noise-free: $(fmt(m(Ψ))) ± $(fmt(se(Ψ)))   predicted $(fmt(predψ))   rel.err $(fmt(norm(m(Ψ) - predψ)/norm(predψ)))")
            println("    bias (MC, plain):        $(fmt(m(A))) ± $(fmt(se(A)))   predicted $(fmt(pred))")
            # error = [p̂₀ - p* + E δ₂ - β] (exact, deterministic) + mean(R) (the O(σ⁴) remainder, MC)
            err = (p̂₀ - bp.p★ + Eδ₂ - pred) + m(R)
            println("    bias - β (control var.): $(fmt(err)) ± $(fmt(se(R)))   /σ⁴: $(fmt(err ./ σ^4))   rel.err $(fmt(norm(err)/norm(pred)))")
        end
    end
end

function sweepK(; σ=0.01, Ks=(5, 10, 15, 20, 30, 40, 60, 80, 100), dt=0.05)
    tt = collect(0:dt:10)
    println("## Components against K, logistic, σ = $σ, Mp1 = $(length(tt))")
    println("  K    N  |β_h|/sd  |β_χᴹᴸᴱ|/sd  |β_χᴵᴿᴸˢ|/sd  |β_S|/sd  |β_n|/sd   ‖ζ‖  ‖χ‖  ‖GᵀS⁻¹μ₂‖  ‖H‖  time(s)")
    for K in Ks
        params = WENDyParameters(Kmax=K, minTestFunInfoNum=1.0, maxTestFunCondNum=1e12)
        bp = biasProblem(biasLogistic!, logisticU, [1.0, 1.0], 0.05, tt, σ; params)
        Kact = size(bp.Φ, 1)
        t = @elapsed bc = biasComponents(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
        r(x) = maximum(abs.(x) ./ bc.sd)
        H = inv(bc.Hinv)
        @printf("%4d %4d  %8.4f  %10.4f  %11.4f  %8.4f  %8.4f  %9.3e %9.3e %9.3e %9.3e  %6.2f\n", Kact, Kact*bp.D,
            r(bc.m.β_h), r(bc.MLE.β_χ), r(bc.IRLS.β_χ), r(bc.m.β_S), r(bc.m.β_n), norm(bc.parts.ζ), norm(bc.parts.χ),
            norm(bc.parts.B - bc.parts.Z), opnorm(H), t)
        println("       β_S = $(fmt(bc.m.β_S))   β_h = $(fmt(bc.m.β_h))   β_n = $(fmt(bc.m.β_n))")
    end
end

logisticH(σ) = (du, u, p, t) -> (du[1] = p[1]*u[1] - p[2]*(u[1]^2 - σ^2); nothing)

function sweepM(; σ=0.02, Mp1s=(51, 101, 201, 401, 801), pairs=PAIRS, seed=1, T=10.0)
    println("## Bias against M, logistic, σ = $σ, T = $T, $(pairs) antithetic pairs per M")
    for Mp1 in Mp1s
        tt = collect(range(0, T, length=Mp1))
        bp = biasProblem(biasLogistic!, logisticU, [1.0, 1.0], 0.05, tt, σ)
        bdh = biasDerivatives(logisticH(σ), bp.D, bp.J)
        bc = biasComponents(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
        q★ = quadratureBias(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
        rng = MersenneTwister(seed)
        ests = (:m, :MLE, :IRLS)
        acc = Dict(e => Dict(k => Vector{Float64}[] for k in (:f, :βh, :βq, :rest)) for e in ests)
        fails = 0
        t = @elapsed for _ in 1:pairs
            z = randn(rng, size(bp.X★))
            rs = map((1, -1)) do s
                U = bp.X★ + s*σ*z
                ms = meanShiftBias(bp.bd, bdh, bp.tt, U, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
                qs = quadratureBias(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★; X=U, bdfit=bdh)
                (; ms, qs)
            end
            ok = all(r -> all(e -> getfield(r.ms, e).converged && getfield(r.qs, e).converged &&
                norm(getfield(r.ms, e).p̂_f - bp.p★) < 0.5, ests), rs)
            ok || (fails += 1; continue)
            for e in ests
                a(f) = (f(rs[1]) + f(rs[2]))/2
                push!(acc[e][:f], a(r -> getfield(r.ms, e).p̂_f) - bp.p★)
                push!(acc[e][:βh], a(r -> getfield(r.ms, e).β_h))
                push!(acc[e][:βq], a(r -> getfield(r.qs, e).β_q))
                push!(acc[e][:rest], a(r -> getfield(r.ms, e).p̂_h - getfield(r.qs, e).β_q) - bp.p★)
            end
        end
        m(v) = mean(v); se(v) = std(v)/sqrt(length(v))
        K = size(bp.Φ, 1)
        println("Mp1 = $Mp1, Δt = $(tt[2]-tt[1]), K = $K, sd = $(fmt(bc.sd)), ‖e_q‖_S⁻¹ = $(@sprintf("%.3e", q★.size)) (√N = $(@sprintf("%.2f", sqrt(q★.N)))), $fails failed pairs, $(round(t, digits=1)) s")
        for e in ests
            b = getfield(bc, e)
            println("  $e")
            println("    bias(p̂_f)                 $(fmt(m(acc[e][:f]))) ± $(fmt(se(acc[e][:f])))   /sd $(fmt(m(acc[e][:f]) ./ bc.sd))")
            sdβh = std(reduce(hcat, acc[e][:βh]); dims=2)[:] .* sqrt(2)  # one pair → one draw (roughly)
            println("    β_h exact (p̂_f - p̂_h)    $(fmt(m(acc[e][:βh]))) ± $(fmt(se(acc[e][:βh])))   second order $(fmt(b.β_h))   (exact - 2nd)/σ⁴ $(fmt((m(acc[e][:βh]) - b.β_h) ./ σ^4))")
            println("    β_q (h fit, noisy data)   $(fmt(m(acc[e][:βq]))) ± $(fmt(se(acc[e][:βq])))   at X* with f $(fmt(getfield(q★, e).β_q))   /sd $(fmt(m(acc[e][:βq]) ./ bc.sd))")
            rest = m(acc[e][:rest]); pred = b.β_χ + b.β_S + b.β_n
            println("    bias - β_h - β_q          $(fmt(rest)) ± $(fmt(se(acc[e][:rest])))   predicted β_χ+β_S+β_n $(fmt(pred))   /sd $(fmt(rest ./ bc.sd))   ×(Mp1-1) $(fmt(rest .* (Mp1 - 1)))")
        end
    end
end

MODE in ("mc", "all") && monteCarlo()
MODE in ("K", "all") && sweepK()
MODE in ("M", "all") && sweepM()
