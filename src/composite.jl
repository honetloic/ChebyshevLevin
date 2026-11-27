"""
    IntegralPiece

One sub-interval of a composite integral. Each piece implements
`estimate(piece; rtol, atol)` and `refine(piece, estimate, budget; rtol, atol)`,
which returns a better estimate or `nothing` when the piece cannot be refined.
"""
abstract type IntegralPiece end

"""
    LevinPiece(integral; order=16, max_refinements=3, fallback=nothing)

Levin integration starting at degrees `order` and `2order`. Each refinement
doubles the degree. Once `max_refinements` is exhausted, an optional `fallback`
`LevinIntegral` (an alternate formulation) is tried once at the final degrees.
"""
struct LevinPiece{I<:LevinIntegral,F<:Union{Nothing,LevinIntegral}} <: IntegralPiece
    integral::I
    order::Int
    max_refinements::Int
    fallback::F
end

LevinPiece(integral::LevinIntegral; order::Integer=16, max_refinements::Integer=3, fallback=nothing) =
    LevinPiece(integral, Int(order), Int(max_refinements), fallback)

"""
    QuadGKPiece(f, a, b; max_refinements=2, options...)

Adaptive Gauss–Kronrod integration of `f` on `(a, b)`. A refinement reruns
QuadGK with `rtol=0` and the piece's share of the global absolute budget.
"""
struct QuadGKPiece{F,T,O} <: IntegralPiece
    f::F
    a::T
    b::T
    max_refinements::Int
    options::O
end

QuadGKPiece(f, a::Real, b::Real; max_refinements::Integer=2, options...) =
    QuadGKPiece(f, promote(float(a), float(b))..., Int(max_refinements), NamedTuple(options))

estimate(p::LevinPiece; rtol, atol) = levin_estimate(p.integral; order=p.order, rtol, atol)

function refine(p::LevinPiece, e::LevinEstimate, budget; rtol, atol)
    e.refinements < p.max_refinements && return refine_order(p.integral, e; rtol, atol)
    (p.fallback === nothing || e.fallback_used) && return nothing
    return levin_estimate(p.fallback; order=e.low_order, higher_order=e.high_order, rtol, atol,
                          refinements=e.refinements, fallback_used=true)
end

function quadgk_checked(p::QuadGKPiece; rtol, atol)
    value, error = QuadGK.quadgk(p.f, p.a, p.b; p.options..., rtol, atol)
    isfinite(value) && isfinite(error) || throw(ArgumentError("QuadGK returned a nonfinite result."))
    return value, error
end

function estimate(p::QuadGKPiece; rtol, atol)
    value, error = quadgk_checked(p; rtol, atol)
    return QuadGKEstimate(value, Float64(error), local_tolerance(value, rtol, atol), 0)
end

function refine(p::QuadGKPiece, e::QuadGKEstimate, budget; rtol, atol)
    e.refinements < p.max_refinements || return nothing
    value, error = quadgk_checked(p; rtol=zero(rtol), atol=min(budget, e.tolerance))
    return QuadGKEstimate(value, Float64(error), local_tolerance(value, rtol, atol), e.refinements + 1)
end

"""
    CompositeEstimate

Sum of the piece estimates. `error_estimate` adds the piece errors and is
checked against `max(atol, rtol*|value|)` of the (possibly cancelling) total.
Each entry of `pieces` is checked against its share of that budget.
"""
struct CompositeEstimate{V,P<:Tuple} <: IntegralEstimate
    value::V
    error_estimate::Float64
    tolerance::Float64
    pieces::P
end

"""
    integrate_composite(pieces; rtol=1e-8, atol=1e-12)

Integrate adjacent pieces (a tuple of `IntegralPiece`s) under one global budget.
Every piece starts with `rtol` and `atol/n`. While the summed error exceeds
`max(atol, rtol*|total|)`, each piece whose error exceeds both its own
tolerance and the per-piece budget `tolerance/n` is refined, until all are
within budget or none can be refined further.
"""
function integrate_composite(pieces::Tuple{Vararg{IntegralPiece}}; rtol::Real=1e-8, atol::Real=1e-12)
    isfinite(rtol) && rtol >= 0 && isfinite(atol) && atol >= 0 ||
        throw(ArgumentError("rtol and atol must be finite and nonnegative."))
    n = length(pieces)
    piece_atol = atol / n
    estimates = map(p -> estimate(p; rtol, atol=piece_atol), pieces)
    total(es) = (sum(e -> e.value, es), sum(e -> e.error_estimate, es))
    value, error = total(estimates)
    tolerance = local_tolerance(value, rtol, atol)
    while isfinite(tolerance) && error > tolerance && tolerance > 0
        budget = tolerance / n
        refined = map(pieces, estimates) do p, e
            e.error_estimate > min(budget, e.tolerance) || return e
            something(refine(p, e, budget; rtol, atol=piece_atol), e)
        end
        all(map(===, refined, estimates)) && break
        estimates = refined
        value, error = total(estimates)
        tolerance = local_tolerance(value, rtol, atol)
    end
    budget = tolerance / n
    final = map(e -> retolerance(e, min(e.tolerance, budget)), estimates)
    return CompositeEstimate(value, error, tolerance, final)
end
