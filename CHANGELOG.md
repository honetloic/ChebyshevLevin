# Changelog

## 0.2.0-alpha.1 (unreleased)

Renamed from ChebyshevLevin to OscillatoryIntegrals (new UUID).

- `LevinIntegral` bundles a `LevinProblem` with its endpoint primitives;
  `integrate(integral, order)` replaces `levin_solve` + `reconstruct_integral`.
- `levin_solve(problem, order)` takes the degree positionally; `LevinResult` is now `LevinSolution`.
- `assemble_operator` removed (assembly is internal).
- New composite integration (`LevinPiece`, `QuadGKPiece`, `integrate_composite`),
  moved from PlungeKerr's three-domain integrator; adds the QuadGK dependency.
- Estimates share the `IntegralEstimate` interface; `tolerance_met(e)` is a function.
- `integrate_composite` splits the budget by need: adaptive pieces (QuadGK) start with
  what the fixed-cost Levin pieces leave of `atol`, and refinements get the budget the
  other pieces leave. A piece passes whenever the total does.

## 0.1.0-alpha.1 (prepared; tag not published by this change)

First portable alpha release, installed from GitHub at `v0.1.0-alpha.1`.
Requires Julia 1.11 or newer; CI targets Julia 1.11 on Linux, macOS and Windows.
MIT licensed. Package identity/UUID is retained.

Generic scalar first-order Levin problems, Chebyshev operator assembly,
row-normalized solves, integral reconstruction, and two-order error estimates.
No PlungeKerr-specific physics is built into this package.
