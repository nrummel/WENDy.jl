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
end
