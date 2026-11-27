# julia --project=. examples/levin_examples.jl
using OscillatoryIntegrals

report(name, e, exact) = println(rpad(name, 28), "degrees ", (e.low_order, e.high_order),
    "  estimated error ", round(e.error_estimate; sigdigits=2),
    "  actual error ", round(abs(e.value - exact); sigdigits=2))

# Ordinary integral ∫₀¹ eˣ e^{25ix} dx.
ω = 25.0
ordinary = LevinIntegral(LevinProblem(exp, (x -> im*ω, x -> 1.0), (0.0, 1.0)), x -> ω*x)
report("ordinary", levin_estimate(ordinary; order=8, rtol=1e-9), expm1(1 + im*ω)/(1 + im*ω))

# Regularized endpoint: x = √(1−r), φ = C/x, p = x²q (infinite oscillations at r = 1).
C = 10.0
singular = LevinIntegral(
    LevinProblem(x -> exp(x)*(-x^2/2 - x + im*C/2), (x -> -x + im*C/2, x -> -x^2/2), (0.0, 1.0));
    lower=q -> q(1.0)*cis(C), upper=q -> 0.0im)
for order in (2, 4, 8, 12)
    report("singular endpoint", levin_estimate(singular; order), -exp(1.0)*cis(C))
end

# Composite: Levin | QuadGK | Levin, refined under one budget.
piece(a, b) = LevinIntegral(LevinProblem(exp, (x -> im*ω, x -> 1.0), (a, b)), x -> ω*x)
result = integrate_composite((LevinPiece(piece(0.0, 0.3); order=4), QuadGKPiece(x -> exp(x)*cis(ω*x), 0.3, 0.7),
                              LevinPiece(piece(0.7, 1.0); order=4)); rtol=1e-12, atol=0.0)
println("composite: error ", abs(result.value - expm1(1 + im*ω)/(1 + im*ω)), ", met ", tolerance_met(result),
        ", Levin degrees ", (result.pieces[1].high_order, result.pieces[3].high_order))
