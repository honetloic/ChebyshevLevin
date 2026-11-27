"""
    IntegralEstimate

An integral value with an absolute error estimate and the tolerance it was
checked against. Subtypes record method-specific details. Estimates are
diagnostics, not rigorous bounds.
"""
abstract type IntegralEstimate end

tolerance_met(e::IntegralEstimate) = e.error_estimate <= e.tolerance

"""
    LevinEstimate

Two-order Levin estimate: `value` at `high_order`, `error_estimate =
|value - low_value|`. `fallback_used` marks an estimate obtained from an
alternate Levin formulation of the same integral.
"""
struct LevinEstimate{V,S0,S1} <: IntegralEstimate
    value::V
    low_value::V
    error_estimate::Float64
    tolerance::Float64
    low_order::Int
    high_order::Int
    low_solution::S0
    high_solution::S1
    refinements::Int
    fallback_used::Bool
end

"""QuadGK estimate; `refinements` counts reruns at a tighter absolute tolerance."""
struct QuadGKEstimate{V} <: IntegralEstimate
    value::V
    error_estimate::Float64
    tolerance::Float64
    refinements::Int
end

# Same estimate, checked against a different tolerance.
retolerance(e::LevinEstimate, tol) = LevinEstimate(e.value, e.low_value, e.error_estimate, tol,
    e.low_order, e.high_order, e.low_solution, e.high_solution, e.refinements, e.fallback_used)
retolerance(e::QuadGKEstimate, tol) = QuadGKEstimate(e.value, e.error_estimate, tol, e.refinements)

local_tolerance(value, rtol, atol) = Float64(max(atol, rtol * abs(value)))

"""
    levin_estimate(integral; order=16, higher_order=2order, rtol=1e-8, atol=0)

Integrate at two polynomial degrees and use their difference as the error
estimate, checked against `max(atol, rtol*|value|)`.
"""
function levin_estimate(integral::LevinIntegral; order::Integer=16, higher_order::Integer=2order,
                        rtol::Real=1e-8, atol::Real=0,
                        refinements::Integer=0, fallback_used::Bool=false)
    0 <= order < higher_order || throw(ArgumentError("Expected 0 <= order < higher_order."))
    low_value, low_solution = integrate(integral, order)
    value, high_solution = integrate(integral, higher_order)
    return LevinEstimate(value, low_value, Float64(abs(value - low_value)),
        local_tolerance(value, rtol, atol), Int(order), Int(higher_order),
        low_solution, high_solution, Int(refinements), fallback_used)
end

"""Double the degree, reusing the previous high-order solution as the comparison."""
function refine_order(integral::LevinIntegral, e::LevinEstimate; rtol, atol)
    order = 2e.high_order
    value, solution = integrate(integral, order)
    return LevinEstimate(value, e.value, Float64(abs(value - e.value)), local_tolerance(value, rtol, atol),
        e.high_order, order, e.high_solution, solution, e.refinements + 1, e.fallback_used)
end
