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
QuadGK with `rtol=0` and the absolute budget the other pieces leave it. `options`
go to `QuadGK.quadgk` (e.g. `maxevals`, which bounds the cost of a tolerance that
roundoff makes unreachable).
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

# Whether a piece's cost grows as its tolerance tightens. Fixed-cost pieces (Levin at given degrees)
# are estimated first, and the adaptive ones share the part of `atol` they leave.
adaptive(::IntegralPiece) = true
adaptive(::LevinPiece) = false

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
    value, error = quadgk_checked(p; rtol=zero(rtol), atol=budget)
    return QuadGKEstimate(value, Float64(error), local_tolerance(value, rtol, atol), e.refinements + 1)
end

"""
    CompositeEstimate

Sum of the piece estimates. `error_estimate` adds the piece errors and is
checked against `tolerance = max(atol, rtol*|value|)` of the (possibly cancelling)
total. Each entry of `pieces` is checked against `max(tolerance/n, its error + (tolerance
− error_estimate)/n)`: every piece passes when the total does, and otherwise the
pieces above the equal share `tolerance/n` fail.
"""
struct CompositeEstimate{V,P<:Tuple} <: IntegralEstimate
    value::V
    error_estimate::Float64
    tolerance::Float64
    pieces::P
end

"""
    integrate_composite(pieces; rtol=1e-8, atol=1e-12)

Integrate adjacent pieces (a tuple of `IntegralPiece`s) under one global budget,
split by need rather than equally:

- Fixed-cost pieces (`LevinPiece`) are estimated first with `rtol` and `atol/n`.
  Adaptive pieces (`QuadGKPiece`) then share what those leave of `atol` (never
  less than `atol/n` each), so a cheap piece's unused share is not wasted.
- While the summed error exceeds `tolerance = max(atol, rtol*|total|)`, each piece
  above its equal share `tolerance/n` (or its own tolerance) is refined against
  the budget the others leave, split among the refined pieces (never less than
  `tolerance/n`), until the total is within tolerance or no piece can be refined.
"""
function integrate_composite(pieces::Tuple{Vararg{IntegralPiece}}; rtol::Real=1e-8, atol::Real=1e-12)
    isfinite(rtol) && rtol >= 0 && isfinite(atol) && atol >= 0 ||
        throw(ArgumentError("rtol and atol must be finite and nonnegative."))
    n = length(pieces)
    piece_atol = atol / n
    fixed = map(p -> adaptive(p) ? nothing : estimate(p; rtol, atol=piece_atol), pieces)
    left = atol - sum(e -> e === nothing ? 0.0 : e.error_estimate, fixed; init=0.0)
    adaptive_atol = max(piece_atol, left / max(count(adaptive, pieces), 1))
    estimates = map((p, e) -> e === nothing ? estimate(p; rtol, atol=adaptive_atol) : e, pieces, fixed)
    total(es) = (sum(e -> e.value, es), sum(e -> e.error_estimate, es))
    value, error = total(estimates)
    tolerance = local_tolerance(value, rtol, atol)
    while isfinite(tolerance) && error > tolerance && tolerance > 0
        share = tolerance / n
        over = map(e -> e.error_estimate > min(share, e.tolerance), estimates)
        within = sum(e -> e.error_estimate, (e for (e, o) in zip(estimates, over) if !o); init=0.0)
        budget = max(share, (tolerance - within) / count(over))
        refined = map(pieces, estimates, over) do p, e, o
            o || return e
            something(refine(p, e, budget; rtol, atol=piece_atol), e)
        end
        all(map(===, refined, estimates)) && break
        estimates = refined
        value, error = total(estimates)
        tolerance = local_tolerance(value, rtol, atol)
    end
    slack = (tolerance - error) / n
    final = map(e -> retolerance(e, max(tolerance / n, e.error_estimate + slack)), estimates)
    return CompositeEstimate(value, error, tolerance, final)
end
