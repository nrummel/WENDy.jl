## β_h on the bias test examples (not in runtests.jl). Run from the WENDy.jl root:
##     julia --project=test test/biasExamples.jl [pairs] [Mp1,Mp1,...] [example...]
## For kaiser, froude and logLotkaVolterra (definitions and exact heat corrections copied from wendyScripts
## src/odes/, commit ed229aa, branch bias-examples), additive isotropic noise σ = ratio · rms(U*), test functions
## held fixed across noise draws AND grids (FixedTestFunctions built once from the noise-free data on the coarsest grid,
## so K and the functions ψₖ(t) are the same at every M), it compares three deterministic values of β_h with the Monte Carlo
## mean of p̂_f - p̂_h over antithetic pairs (the definition of β_h, Lemma H):
##   exact  meanShiftExact with h (roots of the mean estimating equations of f and h; error O(σ⁴Δt)), and
##          without h (reference: the noise-free root; MLE error O(σ⁴ΔtN))
##   X*     p̂_f(X*) - p̂_h(X*) (meanShiftBias at the noise-free data; error O(σ⁴))
##   linear -H⁻¹GᵀS⁻¹μ₂ (biasComponents; error O(σ⁴))
include("biasSetup.jl")
using OrdinaryDiffEqRosenbrock, Printf

function kaiser_f!(du, u, p, t)
    x, y = u[1], u[2]; x² = x^2
    du[1] = y
    du[2] = -p[1]*x + y*(p[2] - p[3]*x² + p[4]*x²^2 - p[5]*x²^3)
    nothing
end
kaiser_h(w) = function (du, u, p, t)
    x, y = u[1], u[2]; x² = x^2; wx = w[1]
    h2 = x² - wx; h4 = x²^2 - 6wx*x² + 3wx^2; h6 = x²^3 - 15wx*x²^2 + 45wx^2*x² - 15wx^3
    du[1] = y
    du[2] = -p[1]*x + y*(p[2] - p[3]*h2 + p[4]*h4 - p[5]*h6)
    nothing
end
function froude_f!(du, u, p, t)
    du[1] = u[2]
    du[2] = p[1]*u[2] - p[2]*u[2]^3 - p[3]*sin(u[1])
    nothing
end
froude_h(w) = function (du, u, p, t)
    du[1] = u[2]
    du[2] = p[1]*u[2] - p[2]*(u[2]^3 - 3w[2]*u[2]) - p[3]*exp(w[1]/2)*sin(u[1])
    nothing
end
function loglv_f!(du, u, p, t)
    du[1] = p[1] - p[2]*exp(u[2])
    du[2] = -p[3] + p[4]*exp(u[1])
    nothing
end
loglv_h(w) = function (du, u, p, t)
    du[1] = p[1] - p[2]*exp(-w[2]/2)*exp(u[2])
    du[2] = -p[3] + p[4]*exp(-w[1]/2)*exp(u[1])
    nothing
end
const EXAMPLES = Dict(
    "kaiser" => (f=kaiser_f!, h=kaiser_h, u₀=[4.0, 0.0], T=30.0, p=[1.0, 1.0, 1.0, 0.144, 0.005]),
    "froude" => (f=froude_f!, h=froude_h, u₀=[0.1, 0.0], T=40.0, p=[1.0, 0.6, 1.0]),
    "logLotkaVolterra" => (f=loglv_f!, h=loglv_h, u₀=log.([33.9, 5.9]), T=20.0, p=[0.55, 0.028, 0.80, 0.024]))

function truthU(ex, Mp1)
    sol = OrdinaryDiffEqRosenbrock.solve(OrdinaryDiffEqRosenbrock.ODEProblem(ex.f, ex.u₀, (0.0, ex.T), ex.p), Rodas5P(); reltol=1e-12, abstol=1e-12,
        saveat=range(0, ex.T, length=Mp1))
    collect(sol.t), reduce(vcat, u' for u in sol.u)
end

fmt(x) = join((@sprintf("% .3e", v) for v in x), " ")
function compare(name; ratios=(0.05, 0.1), Mp1s=(257, 513, 1025, 2049), pairs=4, seed=1)
    ex = EXAMPLES[name]
    D, J = length(ex.u₀), length(ex.p)
    ttref, Xref = truthU(ex, first(Mp1s))
    tf = with_logger(NullLogger()) do
        FixedTestFunctions(ttref, Xref, WENDyParameters())
    end
    bd = biasDerivatives(ex.f, D, J)
    println("## $name: J = $J, K = $(size(tf(ttref)[1], 1)) fixed test functions (reference Mp1 = $(first(Mp1s))), $pairs antithetic pairs")
    for ratio in ratios
        σ = fill(ratio * sqrt(mean(abs2, Xref)), D)
        bdh = biasDerivatives(ex.h(σ .^ 2), D, J)
        println("noise ratio $ratio (σ = $(round(σ[1], sigdigits=3)))")
        for Mp1 in Mp1s
            tt, X★ = truthU(ex, Mp1)
            Φ, Φ̇ = tf(tt)
            bc = biasComponents(bd, tt, X★, Φ, Φ̇, σ, ex.p)
            tex = @elapsed exact = meanShiftExact(bd, tt, X★, Φ, Φ̇, σ, ex.p; bdh)
            exact0 = meanShiftExact(bd, tt, X★, Φ, Φ̇, σ, ex.p)
            jac = biasJacobians(bd, tt, X★, Φ, Φ̇, σ, ex.p)
            nf = meanShiftBias(bd, bdh, tt, X★, Φ, Φ̇, σ, ex.p; jac)
            rng = MersenneTwister(seed)
            acc = Dict(e => Vector{Float64}[] for e in (:m, :MLE, :IRLS))
            fails = 0
            tmc = @elapsed for _ in 1:pairs
                Z = randn(rng, size(X★)) .* σ'
                r = [meanShiftBias(bd, bdh, tt, X★ + s*Z, Φ, Φ̇, σ, ex.p; jac) for s in (1, -1)]
                for e in (:m, :MLE, :IRLS)
                    a, b = getfield(r[1], e), getfield(r[2], e)
                    (a.converged && b.converged && norm(a.p̂_f - ex.p) < norm(ex.p)) || (fails += 1; continue)
                    push!(acc[e], (a.β_h + b.β_h)/2)
                end
            end
            println("  Mp1 = $Mp1: meanShiftExact $(round(tex, digits=1)) s, MC $(round(tmc, digits=1)) s, $fails failed; sd = $(fmt(bc.sd))")
            for e in (:m, :MLE, :IRLS)
                A = acc[e]; mc = mean(A); se = std(A)/sqrt(length(A))
                getfield(exact, e).converged || println("     meanShiftExact did not converge: p̄_f = $(fmt(getfield(exact, e).p̄_f))")
                x, x0, y, z = getfield(exact, e).β_h_exact, getfield(exact0, e).β_h_exact, getfield(nf, e).β_h, getfield(bc, e).β_h
                rel(v) = norm(v - mc) / norm(mc)                                    # relative to ‖β_h‖
                @printf("    %-4s ‖β_h‖/‖sd‖ %.3f, MC se/‖β_h‖ %.1e; ‖error‖/‖β_h‖: exact %.2e  exact w/o h %.2e  X* %.2e  linear %.2e\n",
                    e, norm(mc ./ bc.sd), norm(se) / norm(mc), rel(x), rel(x0), rel(y), rel(z))
            end
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    npairs = parse(Int, get(ARGS, 1, "4"))
    nMp1s = Tuple(parse.(Int, split(get(ARGS, 2, "257,513,1025,2049"), ",")))
    for name in (length(ARGS) > 2 ? ARGS[3:end] : ["logLotkaVolterra", "froude", "kaiser"])
        compare(name; pairs=npairs, Mp1s=nMp1s)
    end
end
