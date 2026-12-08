## Bias components (src/wendyBias.jl) against the second-order term of the actual roots. δ₂ is a quadratic form in ε,
## so E[δ₂] = ∑_b σ_b²δ₂(e_b) is computed exactly from one numerical δ₂ per data entry (finite differences of the root
## along e_b), with no Monte Carlo and nothing taken from the derivation. Each component is checked by switching its
## source off: :split takes S from the noise-free data (removes β_S), :heat subtracts μ₂(p) from r (removes β_h), and
## MLE - m is β_χ. The residual is r(p;X) - r(p*;X*), so that p* is the noise-free root as the theory assumes (the
## weak form's integration error is left out; biases are still measured from the noise-free root of m, which is p*).
include("biasSetup.jl")

@testset "Bias components" begin
    @testset "linear in the state: u' = -pu" begin
        bp = biasProblem(biasDecay!, decayU, [0.5], 1.0, collect(0:0.1:10), 0.01)
        bc = biasComponents(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
        @test bc.m.β_h == [0.0] && bc.m.β_S == [0.0] # Q_α = 0
        @test bc.m.β_n ≈ bc.Hinv * bc.parts.Y rtol=1e-10 # bias(m) = H⁻¹Y (Proposition 1, sanity check)
        @test bc.MLE.total ≈ bc.m.total - bc.Hinv * bc.parts.χ rtol=1e-12
        pref = rootAt(bp, zero(bp.X★), :m)[1]
        for e in (:m, :MLE, :IRLS)
            Eδ₂, p̂₀ = meanδ₂(bp, e)
            @test p̂₀ - pref + Eδ₂ ≈ getfield(bc, e).total rtol=(e == :MLE ? 1e-3 : 1e-5)
        end
    end
    bp = biasProblem(biasLogistic!, logisticU, [1.0, 1.0], 0.05, collect(0:0.1:10), 0.005)
    bc = biasComponents(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
    @testset "the MLE score is WENDy's ∇ℓ (diagReg = 0)" begin
        X = bp.X★ + 0.01*randn(MersenneTwister(1), size(bp.X★))
        b = vec(-bp.Φ̇ * X)
        params = WENDyParameters(diagReg=0.0)
        wform = WENDy.weakForm(biasLogistic!, bp.tt, X, bp.Φ, bp.Φ̇, bp.σ, b, 2)
        prob = WENDyProblem(bp.tt, X, bp.Φ, bp.Φ̇, bp.σ, b, wform, params)
        p = [1.1, 0.9]
        @test scoreFun(bp, X - bp.X★, :MLE; exact=false)(p) ≈ ∇ℓ(prob, p) rtol=1e-8
        @test biasComponents(prob, p; bd=bp.bd).Hinv ≈ Ĉ(prob, p) rtol=1e-8
    end
    @testset "mean scores at p* (Proposition 1 (i))" begin
        (; B, χ) = bc.parts
        Eψ₂ᵐ, ψ₀ᵐ = meanψ₂(bp, :m)
        @test Eψ₂ᵐ ≈ B rtol=1e-5
        Eψ₂ᴵ, _ = meanψ₂(bp, :IRLS)
        @test Eψ₂ᴵ ≈ B + χ rtol=1e-5
        Eψ₂ᴹ, ψ₀ᴹ = meanψ₂(bp, :MLE)
        @test ψ₀ᴹ - ψ₀ᵐ + Eψ₂ᴹ ≈ B + χ rtol=1e-5
    end
    @testset "logistic: every component against the roots" begin
        pref = rootAt(bp, zero(bp.X★), :m)[1]
        for e in (:m, :MLE, :IRLS), v in (:wendy, :split, :heat)
            Eδ₂, p̂₀ = meanδ₂(bp, e; variant=v)
            b = getfield(bc, e)
            pred = b.total - (v == :split ? b.β_S : v == :heat ? b.β_h : zero(b.total))
            # m and IRLS with S and r as WENDy has them: E[δ₂] is exactly the prediction (up to the finite differences).
            # The MLE's χ and the subtracted μ₂(p) also move the noise-free root, by -H⁻¹χ (or -β_h) plus O(σ⁴): there
            # the relative error is O(σ²) (2e-4 at σ = 0.0025, 8e-4 at 0.005, 3e-3 at 0.01).
            tol = (e == :MLE || v == :heat) ? 2e-3 : 1e-5
            @test norm(p̂₀ - pref + Eδ₂ - pred) < tol * norm(pred)
        end
    end
    @testset "exact mean shift β_h = p̂_f - p̂_h and integration error β_q" begin
        # u' = -pu: h = f (the drift is linear in u), so β_h = 0 exactly
        bpd = biasProblem(biasDecay!, decayU, [0.5], 1.0, collect(0:0.1:10), 0.01)
        U = bpd.X★ + 0.01*randn(MersenneTwister(2), size(bpd.X★))
        msd = meanShiftBias(bpd.bd, bpd.bd, bpd.tt, U, bpd.Φ, bpd.Φ̇, bpd.σ, bpd.p★)
        @test all(e -> getfield(msd, e).converged && abs(only(getfield(msd, e).β_h)) < 1e-12, (:m, :MLE, :IRLS))
        # logistic: h = p₁u - p₂(u² - σ²). An antithetic pair cancels the odd terms; its mean agrees with the
        # second-order β_h up to O(σ²) relative
        σ = bp.σ[1]
        bdh = biasDerivatives((du, u, p, t) -> (du[1] = p[1]*u[1] - p[2]*(u[1]^2 - σ^2); nothing), 1, 2)
        Z = σ*randn(MersenneTwister(3), size(bp.X★))
        ms₊, ms₋ = (meanShiftBias(bp.bd, bdh, bp.tt, bp.X★ + s*Z, bp.Φ, bp.Φ̇, bp.σ, bp.p★) for s in (1, -1))
        for e in (:m, :MLE, :IRLS)
            a, b = getfield(ms₊, e), getfield(ms₋, e)
            @test a.converged && b.converged
            @test (a.β_h + b.β_h)/2 ≈ getfield(bc, e).β_h rtol=2e-3
        end
        # β_q at the noise-free data: for m and IRLS the root without e_q is p*, and the linearization is close
        q = quadratureBias(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
        @test q.e_q ≈ bp.r★
        for e in (:m, :IRLS)
            @test getfield(q, e).p̂₀ ≈ bp.p★ atol=1e-10
            @test getfield(q, e).β_q ≈ rootAt(bp, zero(bp.X★), e; exact=false)[1] - bp.p★ rtol=1e-8
        end
        @test q.β_q_lin ≈ q.m.β_q rtol=1e-2
        # from noisy data with the h fit (the way an experiment uses it): close to the deterministic value
        qh = quadratureBias(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★; X=bp.X★ + Z, bdfit=bdh)
        @test all(e -> isapprox(getfield(qh, e).β_q, getfield(q, e).β_q; rtol=1e-2), (:m, :MLE, :IRLS))
    end
    @testset "β_h^exact: the mean estimating equation (meanShiftExact)" begin
        p = [1.1, 0.9]
        # one Gauss–Hermite node is the noise-free data: the same scores as _biasScores at X*
        a = WENDy._meanScores(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, p; n=1)
        b = _biasScores(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, p)
        @test all(e -> getfield(a, e) ≈ getfield(b, e), (:m, :MLE, :IRLS))
        # the fast scores (S̄ from one factor, P̄ never formed) against the dense mean weak form, with noise (n = 3)
        w = WENDy._meanWeak(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, p; n=3)
        Sf = cholesky(Symmetric(w.S)); y = Sf \ w.r; ψI = w.G' * y
        c = [dot(y, view(w.P,:,:,j) * y) for j in 1:bp.J]
        t = [tr(Sf \ view(w.P,:,:,j)) for j in 1:bp.J]
        dense = (IRLS=ψI, m=ψI - c, MLE=ψI - c + t)
        fast = WENDy._meanScores(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, p; n=3)
        @test all(e -> isapprox(getfield(fast, e), getfield(dense, e); rtol=1e-10), (:m, :MLE, :IRLS))
        dims = WENDy.WENDyDims(; D=bp.D, J=bp.J, Mp1=size(bp.Φ, 2), K=size(bp.Φ, 1))
        @test WENDy._meanS(WENDy._meanMoments(bp.bd, bp.tt, bp.X★, bp.σ, p; n=3), bp.Φ, bp.Φ̇, bp.σ, dims) ≈ w.S rtol=1e-12
        ex = meanShiftExact(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★)
        ex3 = meanShiftExact(bp.bd, bp.tt, bp.X★, bp.Φ, bp.Φ̇, bp.σ, bp.p★; n=3)
        for e in (:m, :MLE, :IRLS)
            x = getfield(ex, e)
            @test x.converged
            @test x.p̂₀ ≈ rootAt(bp, zero(bp.X★), e; exact=false)[1] rtol=1e-10
            # the logistic drift is quadratic, so 3 nodes are already exact
            @test getfield(ex3, e).β_h_exact ≈ x.β_h_exact rtol=1e-10
            # the second-order β_h is its leading term (O(σ²) relative)
            @test x.β_h_exact ≈ getfield(bc, e).β_h rtol=5e-3
        end
        # u' = -pu: the means are the values at X*, β_h^exact = 0
        bpd = biasProblem(biasDecay!, decayU, [0.5], 1.0, collect(0:0.1:10), 0.01)
        exd = meanShiftExact(bpd.bd, bpd.tt, bpd.X★, bpd.Φ, bpd.Φ̇, bpd.σ, bpd.p★; n=3)
        @test all(e -> abs(only(getfield(exd, e).β_h_exact)) < 1e-12, (:m, :MLE, :IRLS))
    end
    @testset "analytic score jacobians against ForwardDiff" begin
        # a drift nonlinear in p (the same data as the logistic at p = (1, 1)), so the ∂²r and ∂²L terms are not zero
        nlLogistic!(du, u, p, t) = (du[1] = p[1] * u[1] * (1 - u[1] / p[2]); nothing)
        bpn = biasProblem(nlLogistic!, logisticU, [1.0, 1.0], 0.05, collect(0:0.1:10), 0.05)
        X = bpn.X★ + 0.05 * randn(MersenneTwister(1), size(bpn.X★))
        p = [1.1, 0.9]
        odd, even = 1:2:length(bpn.tt), 2:2:length(bpn.tt)
        # own S; S from X★ (S*); split: r from the odd points, S from the even ones
        variants = ((; Xr=X, tt=bpn.tt, Φ=bpn.Φ, Φ̇=bpn.Φ̇, kw=(;)),
            (; Xr=X, tt=bpn.tt, Φ=bpn.Φ, Φ̇=bpn.Φ̇, kw=(; XS=bpn.X★)),
            (; Xr=X[odd,:], tt=bpn.tt[odd], Φ=bpn.Φ[:,odd], Φ̇=bpn.Φ̇[:,odd],
               kw=(; XS=X[even,:], ttS=bpn.tt[even], ΦS=bpn.Φ[:,even], Φ̇S=bpn.Φ̇[:,even])))
        for v in variants
            sc(q) = _biasScores(bpn.bd, v.tt, v.Xr, v.Φ, v.Φ̇, bpn.σ, q; v.kw...)   # generic in q: ForwardDiff
            jac(e) = WENDy._biasScoresJac(bpn.bd, v.tt, v.Xr, v.Φ, v.Φ̇, bpn.σ, p, e; v.kw...)
            for e in (:IRLS, :m, :MLE)
                ψ, Jan = jac(e)
                @test ψ ≈ getfield(sc(p), e) rtol=1e-12
                @test Jan ≈ ForwardDiff.jacobian(q -> getfield(sc(q), e), p) rtol=1e-10
            end
            # the log-det part of the MLE alone (small next to m's)
            @test jac(:MLE)[2] - jac(:m)[2] ≈ ForwardDiff.jacobian(q -> (s = sc(q); s.MLE - s.m), p) rtol=1e-10
        end
        # the mean scores (meanShiftExact), with noise (n = 3): the fast _meanScores is Float64 only, so ForwardDiff
        # goes through the dense mean weak form (_meanWeak, generic in p) and the same three equations
        function denseMean(q)
            w = WENDy._meanWeak(bpn.bd, bpn.tt, bpn.X★, bpn.Φ, bpn.Φ̇, bpn.σ, q; n=3)
            Sf = cholesky(Symmetric(w.S)); y = Sf \ w.r; ψI = w.G' * y
            c = [dot(y, view(w.P,:,:,j) * y) for j in 1:bpn.J]
            t = [tr(Sf \ view(w.P,:,:,j)) for j in 1:bpn.J]
            (IRLS=ψI, m=ψI - c, MLE=ψI - c + t)
        end
        mjac(e) = WENDy._meanScoresJac(bpn.bd, bpn.tt, bpn.X★, bpn.Φ, bpn.Φ̇, bpn.σ, p, e; n=3)
        for e in (:IRLS, :m, :MLE)
            ψ, Jan = mjac(e)
            @test ψ ≈ getfield(WENDy._meanScores(bpn.bd, bpn.tt, bpn.X★, bpn.Φ, bpn.Φ̇, bpn.σ, p; n=3), e) rtol=1e-12
            @test Jan ≈ ForwardDiff.jacobian(q -> getfield(denseMean(q), e), p) rtol=1e-10
        end
        @test mjac(:MLE)[2] - mjac(:m)[2] ≈ ForwardDiff.jacobian(q -> (s = denseMean(q); s.MLE - s.m), p) rtol=1e-10
    end
end
