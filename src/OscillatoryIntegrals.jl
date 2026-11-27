"""
    OscillatoryIntegrals

Numerical methods for oscillatory integrals.

- `LevinProblem`, `levin_solve`: Chebyshev collocation for the Levin equation
  `a1(x) q'(x) + a0(x) q(x) = f(x)`.
- `LevinIntegral`: a Levin problem plus the primitive at both integration bounds.
- `LevinPiece`, `QuadGKPiece`, `integrate_composite`: adjacent pieces integrated
  with different methods under one global error budget.
"""
module OscillatoryIntegrals

using LinearAlgebra
import QuadGK

include("chebyshev.jl")
include("levin.jl")
include("estimates.jl")
include("composite.jl")

export LevinProblem, LevinSolution, levin_solve
export LevinIntegral, integrate, levin_estimate
export IntegralEstimate, LevinEstimate, QuadGKEstimate, tolerance_met
export IntegralPiece, LevinPiece, QuadGKPiece, CompositeEstimate, integrate_composite

end # module
