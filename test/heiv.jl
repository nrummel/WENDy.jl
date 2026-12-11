## HEIV (src/wendyOptim.jl): the Mahalanobis estimator of linear (or affine) problems by a safeguarded eigenvector
## fixed point, against TrustRegion(objective=:mahalanobis). Included from runtests.jl, which defines CASES and simulate.
@testset "HEIV" begin
    quiet(f) = with_logger(f, NullLogger())
    alg_m = WENDy.TrustRegion(objective=:mahalanobis)
    for c in filter(c -> c.lip, CASES) # linear and affine, Normal and LogNormal
        @testset "$(c.name)" begin
            tt, U = simulate(c.f!, c.u₀, c.tRng, c.dt, c.pstar, c.dist, c.nr)
            J = length(c.pstar)
            prob = quiet(() -> WENDyProblem(tt, U, c.f!, J; linearInParameters=true, noiseDist=c.dist, params=c.params))
            p₀ = c.pstar .* (1 .+ 0.1 .* randn(MersenneTwister(6), J))
            t = quiet(() -> solve(prob, p₀, c.params; alg=alg_m))
            h = quiet(() -> solve(prob, p₀, c.params; alg=WENDy.HEIV()))
            # the same estimator as TrustRegion(objective=:mahalanobis)
            @test h isa WENDySolution && h.retcode == :success && h.alg == "HEIV" && isnothing(h.û₀)
            @test h.iterates[:,1] == p₀ && size(h.iterates) == (J, h.iterations + 1) && h.p̂ == h.iterates[:,end]
            @test h.p̂ ≈ t.p̂ rtol=1e-6
            @test m(prob, h.p̂) <= m(prob, t.p̂) * (1 + 1e-10)
            # the pencil: ∇m = ((A - E)q)[2:end], qᵀAq = qᵀEq = 2m, and q̂ = [1; p̂] is an eigenvector with λ = 1
            wf, δ = prob.ws.wform, prob.ws.diagReg
            cov = WENDy._freshCovariance(prob.ws.cov)
            Ū = [-wf.b wf.G]
            s₀ = WENDy._heivState(wf, cov, δ, p₀)
            A, E = WENDy._heivPencil(wf, s₀, Ū, δ)
            q₀ = [1; p₀]
            @test s₀.m ≈ m(prob, p₀) rtol=1e-10
            @test ((A - E) * q₀)[2:end] ≈ ∇m(prob, p₀) rtol=1e-8
            @test dot(q₀, A*q₀) ≈ 2s₀.m rtol=1e-10
            @test dot(q₀, E*q₀) ≈ 2s₀.m rtol=1e-10
            ŝ = WENDy._heivState(wf, cov, δ, h.p̂)
            Â, Ê = WENDy._heivPencil(wf, ŝ, Ū, δ)
            q̂ = [1; h.p̂]
            @test norm((Â - Ê) * q̂) <= 1e-6 * norm(Â * q̂)
            # S built from L(p) instead of the blocks: the same iteration
            wsF = WENDy.WENDyWorkspace(wf, c.params; cov=WENDy.FactorCovariance())
            probF = WENDyProblem(prob.dims, prob.tt, prob.X, prob.Φ, prob.Φ̇, prob.σ, prob.σKnown, prob.b,
                prob.noiseDist, prob.constraints, wsF)
            hF = quiet(() -> solve(probF, p₀, c.params; alg=WENDy.HEIV()))
            @test hF.p̂ ≈ h.p̂ rtol=1e-8
            @test hF.alg == "HEIV"
        end
    end
    # box constraints (Lotka-Volterra)
    c = CASES[2]
    tt, U = simulate(c.f!, c.u₀, c.tRng, c.dt, c.pstar, c.dist, c.nr)
    build(cons) = quiet(() -> WENDyProblem(tt, U, c.f!, 4; linearInParameters=true, params=c.params, constraints=cons))
    p₀ = c.pstar .* (1 .+ 0.1 .* randn(MersenneTwister(6), 4))
    free = quiet(() -> solve(build(nothing), p₀, c.params; alg=WENDy.HEIV()))
    # a box around the minimizer changes nothing
    loose = quiet(() -> solve(build([(0.0, 5.0) for _ in 1:4]), p₀, c.params; alg=WENDy.HEIV()))
    @test loose.alg == "HEIV"
    @test loose.p̂ ≈ free.p̂ rtol=1e-10
    # a box that cuts it off: HEIV hands off to tron, which finds the constrained minimizer
    hi₁ = 0.95 * free.p̂[1]
    cons = [(0.0, hi₁), (0.0, 5.0), (0.0, 5.0), (0.0, 5.0)]
    probc = build(cons)
    hc = quiet(() -> solve(probc, p₀, c.params; alg=WENDy.HEIV()))
    tc = quiet(() -> solve(probc, p₀, c.params; alg=alg_m))
    @test hc.alg == "HEIV+TrustRegion(objective=:mahalanobis)" && hc.retcode == tc.retcode
    @test all(first.(cons) .<= hc.p̂ .<= last.(cons))
    @test hc.p̂[1] ≈ hi₁ rtol=1e-6
    @test m(probc, hc.p̂) ≈ m(probc, tc.p̂) rtol=1e-8
    @test hc.iterates[:,1] == clamp.(p₀, first.(cons), last.(cons)) || hc.iterates[:,1] == p₀
    # ... or, with fallback=:none, stops at the boundary with :failed, in the box and below m(p₀)
    hn = quiet(() -> solve(probc, p₀, c.params; alg=WENDy.HEIV(fallback=:none)))
    p₀c = clamp.(p₀, first.(cons), last.(cons))
    @test hn.retcode == :failed && hn.alg == "HEIV" && all(first.(cons) .<= hn.p̂ .<= last.(cons))
    @test m(probc, hn.p̂) < m(probc, p₀c)
    # limits
    s = quiet(() -> solve(build(nothing), p₀, WENDyParameters(Kmax=25, optimMaxiters=1); alg=WENDy.HEIV(fallback=:none)))
    @test s.retcode == :maxiters && s.iterations == 1
    s = quiet(() -> solve(build(nothing), p₀, WENDyParameters(Kmax=25, optimTimelimit=1e-9); alg=WENDy.HEIV()))
    @test s.retcode == :timelimit && s.iterations == 1
    # only for linear (affine) problems
    c = only(filter(c -> startswith(c.name, "Goodwin"), CASES))
    tt, U = simulate(c.f!, c.u₀, c.tRng, c.dt, c.pstar, c.dist, c.nr)
    probN = quiet(() -> WENDyProblem(tt, U, c.f!, length(c.pstar); noiseDist=c.dist, params=c.params))
    @test_throws ArgumentError solve(probN, c.pstar, c.params; alg=WENDy.HEIV())
    @test_throws ArgumentError WENDy.HEIV(fallback=:newton)
end
