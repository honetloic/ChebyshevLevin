"""
    LevinProblem(rhs, (a0, a1), (left, right))

The Levin equation `a1(x) q′(x) + a0(x) q(x) = rhs(x)` on `left < x < right`.
Coefficients are callables returning real or complex scalars; they are only
evaluated at interior collocation nodes. Coordinate changes and endpoint
regularizations belong to the caller.
"""
struct LevinProblem{F,A0,A1,T<:AbstractFloat}
    rhs::F
    a0::A0
    a1::A1
    left::T
    right::T
    function LevinProblem(rhs::F, (a0, a1)::Tuple{A0,A1}, domain::Tuple{Real,Real}) where {F,A0,A1}
        left, right = promote(float.(domain)...)
        isfinite(left) && isfinite(right) && left < right ||
            throw(ArgumentError("Expected finite endpoints with left < right."))
        return new{F,A0,A1,typeof(left)}(rhs, a0, a1, left, right)
    end
end

"""
    LevinSolution

Chebyshev approximation of the auxiliary function `q` on the problem interval.
`solution(x)` evaluates it; `solution.coefficients` are ordered `T₀, T₁, …`.
"""
struct LevinSolution{P<:LevinProblem,C<:AbstractVector}
    problem::P
    coefficients::C
end

order(solution::LevinSolution) = length(solution.coefficients) - 1

function (solution::LevinSolution)(x::Real)
    (; left, right) = solution.problem
    left <= x <= right || throw(DomainError(x, "Outside the Levin problem interval."))
    return clenshaw(solution.coefficients, 2(x - left) / (right - left) - 1)
end

"""
    levin_solve(problem, order) -> LevinSolution

Solve the collocation system at polynomial degree `order` (`order + 1` interior
Chebyshev nodes). Each row is scaled by its largest entry before the direct
solve; this balances the equations without changing them.
"""
function levin_solve(problem::LevinProblem, order::Integer)
    order >= 0 || throw(ArgumentError("order must be nonnegative."))
    (; left, right) = problem
    T = typeof(left)
    ξ = chebyshev_nodes(T, order + 1)
    x = @. left + (right - left) * (ξ + 1) / 2
    basis, deriv = chebyshev_basis(ξ, order)
    a0, a1, f = problem.a0.(x), problem.a1.(x), problem.rhs.(x)
    all(isfinite, a0) && all(isfinite, a1) && all(isfinite, f) ||
        throw(ArgumentError("Levin coefficients must be finite at the collocation nodes."))
    matrix = a0 .* basis .+ (a1 .* (2 / (right - left))) .* deriv
    scale = map(s -> iszero(s) ? one(s) : s, vec(maximum(abs, matrix; dims=2)))
    return LevinSolution(problem, (matrix ./ scale) \ (f ./ scale))
end

"""
    LevinIntegral(problem; lower, upper)
    LevinIntegral(problem, phase)

A definite integral represented by a Levin problem: its value is
`upper(q) - lower(q)`, where `lower` and `upper` map the auxiliary solution `q`
to the primitive at the original lower/upper integration bounds (including any
coordinate scaling, phase factor, or known endpoint limit).

The two-argument form is the ordinary case `∫ f exp(im*phase) dx` with
`q′ + im*phase′*q = f` and finite endpoint phases.
"""
struct LevinIntegral{P<:LevinProblem,L,U}
    problem::P
    lower::L
    upper::U
end

LevinIntegral(problem::LevinProblem; lower, upper) = LevinIntegral(problem, lower, upper)

function LevinIntegral(problem::LevinProblem, phase)
    (; left, right) = problem
    return LevinIntegral(problem;
        lower=q -> q(left) * cis(phase(left)),
        upper=q -> q(right) * cis(phase(right)))
end

"""Value of the integral from an auxiliary solution."""
function integrate(integral::LevinIntegral, solution::LevinSolution)
    value = integral.upper(solution) - integral.lower(solution)
    isfinite(value) || throw(ArgumentError("Endpoint reconstruction must be finite."))
    return value
end

"""    integrate(integral::LevinIntegral, order) -> (value, solution)"""
function integrate(integral::LevinIntegral, order::Integer)
    solution = levin_solve(integral.problem, order)
    return integrate(integral, solution), solution
end
