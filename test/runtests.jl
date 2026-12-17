using Test, OscillatoryIntegrals
using OscillatoryIntegrals: chebyshev_nodes, chebyshev_basis, clenshaw

# ∫₀¹ eˣ e^{iωx} dx and its Levin equation q′ + iωq = eˣ.
const ω = 25.0
exact(a, b) = (exp((1 + im*ω)*b) - exp((1 + im*ω)*a)) / (1 + im*ω)
ordinary(a, b) = LevinIntegral(LevinProblem(exp, (x -> im*ω, x -> 1.0), (a, b)), x -> ω*x)

@testset "OscillatoryIntegrals" begin
    @testset "Chebyshev" begin
        ξ = chebyshev_nodes(Float64, 7)
        T, dT = chebyshev_basis(ξ, 5)
        for k in 0:5
            @test T[:, k+1] ≈ cos.(k .* acos.(ξ))
            @test dT[:, k+1] ≈ [k == 0 ? 0.0 : k*sin(k*acos(x))/sqrt(1 - x^2) for x in ξ]
        end
        c = [0.3, -1.2, 0.5, 2.0]
        @test clenshaw(c, 0.37) ≈ sum(c[k+1]*cos(k*acos(0.37)) for k in 0:3)
    end

    @testset "Levin solve" begin
        # x q′ + 2q = 2 + 3x has the polynomial solution q = 1 + x.
        sol = levin_solve(LevinProblem(x -> 2 + 3x, (x -> 2.0, x -> x), (0.0, 1.0)), 8)
        @test sol(0.5) ≈ 1.5
        @test OscillatoryIntegrals.order(sol) == 8
        @test_throws DomainError sol(1.5)
        @test_throws ArgumentError LevinProblem(exp, (exp, exp), (1.0, 0.0))
    end

    @testset "Pre-refactor regression" begin
        problem = LevinProblem(x -> cos(3x) + im*x^2, (x -> 1 + x, x -> 0.5 + x^2), (0.2, 1.7))
        integral = LevinIntegral(problem, x -> 5x)
        @test levin_solve(problem, 24).coefficients[1:3] ≈
            [0.7532984267771575 + 0.13006417173741786im, -0.9933303964649002 + 0.35307333081644926im,
             0.3240476476427696 - 0.0050104857027307515im] rtol=1e-14
        @test first(integrate(integral, 24)) ≈ -1.7406336763535821 - 1.862848355257999im rtol=1e-14
        e = levin_estimate(integral; order=12)
        @test e.error_estimate ≈ 0.2949967378088843 rtol=1e-12
    end

    @testset "Integrals and estimates" begin
        value, _ = integrate(ordinary(0.0, 1.0), 24)
        @test value ≈ exact(0.0, 1.0) rtol=1e-12
        e = levin_estimate(ordinary(0.0, 1.0); order=12, rtol=1e-10)
        @test tolerance_met(e)
        @test (e.low_order, e.high_order) == (12, 24)
        @test abs(e.value - exact(0.0, 1.0)) <= e.error_estimate + 1e-14
        # Custom primitives: reversed coordinate y = 1 - x.
        reversed = LevinIntegral(LevinProblem(y -> exp(1 - y), (y -> im*ω, y -> -1.0), (0.0, 1.0));
            lower=q -> q(1.0), upper=q -> q(0.0)*cis(ω))
        @test first(integrate(reversed, 24)) ≈ exact(0.0, 1.0) rtol=1e-12
    end

    @testset "Composite integration" begin
        pieces(order; levin_refinements=3, fallback=nothing) = (
            LevinPiece(ordinary(0.0, 0.3); order, max_refinements=levin_refinements),
            QuadGKPiece(x -> exp(x)*cis(ω*x), 0.3, 0.7),
            LevinPiece(ordinary(0.7, 1.0); order, max_refinements=levin_refinements, fallback))
        result = integrate_composite(pieces(16); rtol=1e-10, atol=0.0)
        @test tolerance_met(result)
        @test result.value ≈ exact(0.0, 1.0) rtol=1e-10
        @test all(tolerance_met, result.pieces)

        refined = integrate_composite(pieces(2); rtol=1e-12, atol=0.0)
        @test refined.pieces[1].refinements > 0
        @test refined.pieces[1].high_order == 4 * 2^refined.pieces[1].refinements
        @test refined.value ≈ exact(0.0, 1.0) rtol=1e-11

        stuck = integrate_composite(pieces(2; levin_refinements=0); rtol=1e-12, atol=0.0)
        @test !tolerance_met(stuck)
        rescued = integrate_composite(pieces(2; levin_refinements=0, fallback=ordinary(0.7, 1.0)); rtol=1e-12, atol=0.0)
        @test rescued.pieces[3].fallback_used
        @test rescued.pieces[3].refinements == 0
    end

    @testset "Composite budget split by need" begin
        # An adaptive piece with prescribed errors that records the atol it is given.
        struct Recorder <: IntegralPiece
            errors::Vector{Float64}  # error of the first estimate, then of each refinement
            atols::Vector{Float64}
        end
        Recorder(errors) = Recorder(errors, Float64[])
        function OscillatoryIntegrals.estimate(p::Recorder; rtol, atol)
            push!(p.atols, atol)
            return QuadGKEstimate(0.0im, p.errors[1], atol, 0)
        end
        function OscillatoryIntegrals.refine(p::Recorder, e::QuadGKEstimate, budget; rtol, atol)
            e.refinements + 1 < length(p.errors) || return nothing
            push!(p.atols, budget)
            return QuadGKEstimate(0.0im, p.errors[e.refinements + 2], budget, e.refinements + 1)
        end
        levin(a, b) = LevinPiece(ordinary(a, b); order=16)  # error ~1e-15, far below atol
        atol = 1e-6

        # The adaptive piece starts with what the Levin pieces leave, not atol/3.
        r = Recorder([0.9atol])
        c = integrate_composite((levin(0.0, 0.3), r, levin(0.7, 1.0)); rtol=0.0, atol)
        levin_error = c.pieces[1].error_estimate + c.pieces[3].error_estimate
        @test r.atols == [atol - levin_error]
        @test tolerance_met(c) && all(tolerance_met, c.pieces)  # 0.9atol > atol/3 still passes

        # A refinement gets the budget the pieces within their share leave.
        r = Recorder([1.5atol, 0.5atol])
        c = integrate_composite((levin(0.0, 0.3), r, levin(0.7, 1.0)); rtol=0.0, atol)
        @test r.atols[2] == atol - levin_error
        @test tolerance_met(c) && c.pieces[2].refinements == 1

        # Never tighter than the equal share; a failing total flags the pieces above it.
        r1, r2 = Recorder([0.6atol]), Recorder([0.6atol])
        c = integrate_composite((r1, r2); rtol=0.0, atol)
        @test r1.atols == r2.atols == [atol / 2]
        @test !tolerance_met(c) && !any(tolerance_met, c.pieces)
        ok, bad = Recorder([0.1atol]), Recorder([1.5atol])
        c = integrate_composite((ok, bad); rtol=0.0, atol)
        @test !tolerance_met(c) && tolerance_met(c.pieces[1]) && !tolerance_met(c.pieces[2])
    end
end
