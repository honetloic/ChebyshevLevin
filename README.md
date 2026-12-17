# OscillatoryIntegrals.jl

Numerical methods for oscillatory integrals (Julia 1.11+, MIT).

- **Levin–Chebyshev collocation** for the scalar Levin equation
  `a1(x) q′(x) + a0(x) q(x) = f(x)`, including user-supplied endpoint
  regularizations.
- **Composite integration**: adjacent pieces, each integrated by Levin or QuadGK,
  refined under one global error budget.

The package is physics-free; coordinate changes and regularizations belong to
the caller.

## Levin integrals

For `∫ f(x) exp(i φ(x)) dx` solve `q′ + i φ′ q = f`; the primitive is `q exp(iφ)`.

```julia
using OscillatoryIntegrals

φ(x) = 25x
problem  = LevinProblem(exp, (x -> 25im, x -> 1.0), (0.0, 1.0))   # rhs, (a0, a1), interval
integral = LevinIntegral(problem, φ)

value, q = integrate(integral, 16)          # fixed polynomial degree
e = levin_estimate(integral; order=8, rtol=1e-10)
e.value, e.error_estimate, tolerance_met(e)  # error = |I(2·order) − I(order)|
```

After a coordinate change or scaling, give the primitive at the *original*
lower/upper bounds explicitly; a known endpoint limit can be supplied directly:

```julia
# x = √(1−r), φ = C/x, p = x² q: the integrand oscillates infinitely fast at r = 1.
C = 10.0
problem  = LevinProblem(x -> exp(x)*(-x^2/2 - x + im*C/2), (x -> -x + im*C/2, x -> -x^2/2), (0.0, 1.0))
integral = LevinIntegral(problem; lower = q -> q(1.0)*cis(C),  # r = 0 ↔ x = 1
                                  upper = q -> 0.0im)          # limit at r = 1
integrate(integral, 12)[1] ≈ -exp(1)*cis(C)
```

## Composite integrals

```julia
pieces = (LevinPiece(integral_a; order=32),            # doubles its degree when refined
          QuadGKPiece(f, r1, r2),                      # reruns with a tighter atol when refined
          LevinPiece(integral_b; order=32, fallback=alternate_b))
result = integrate_composite(pieces; rtol=1e-8, atol=1e-12)
result.value, result.error_estimate, tolerance_met(result), result.pieces
```

The budget is split by need. Levin pieces (fixed cost) start with `rtol` and
`atol/n`; QuadGK pieces then share what they leave of `atol`. While the summed
error exceeds `max(atol, rtol·|total|)`, pieces above their equal share are refined
against the budget the others leave (up to `max_refinements` each; a Levin
`fallback` formulation is tried once after that). Pass `maxevals` to a
`QuadGKPiece` when roundoff may put its error floor above the budget. New piece types implement `estimate(piece; rtol, atol)` and
`refine(piece, estimate, budget; rtol, atol)`.

Error estimates compare two discretizations; they are diagnostics, not bounds.

## Layout

| File | Contents |
|---|---|
| `src/chebyshev.jl` | Chebyshev nodes, basis matrices, Clenshaw evaluation |
| `src/levin.jl` | `LevinProblem`, `LevinSolution`, `levin_solve`, `LevinIntegral`, `integrate` |
| `src/estimates.jl` | `IntegralEstimate` types and `levin_estimate` |
| `src/composite.jl` | `IntegralPiece`s and `integrate_composite` |

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. examples/levin_examples.jl
```
