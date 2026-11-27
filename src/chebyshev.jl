# Chebyshev polynomials on [-1, 1].

"""Interior Chebyshev–Gauss nodes ξ_j = cos((2j+1)π/(2n)), j = 0..n-1 (right to left)."""
chebyshev_nodes(::Type{T}, n::Integer) where {T} = [cospi(T(2j + 1) / T(2n)) for j in 0:n-1]

"""
    chebyshev_basis(nodes, order) -> (T, T′)

Matrices `T[j, k+1] = T_k(ξ_j)` and `T′[j, k+1] = T_k′(ξ_j)` for `k = 0..order`.
"""
function chebyshev_basis(nodes::AbstractVector{T}, order::Integer) where {T}
    n = length(nodes)
    basis = zeros(T, n, order + 1)
    deriv = zeros(T, n, order + 1)
    basis[:, 1] .= one(T)
    if order >= 1
        basis[:, 2] .= nodes
        deriv[:, 2] .= one(T)
    end
    for k in 2:order, j in 1:n
        basis[j, k+1] = 2nodes[j] * basis[j, k] - basis[j, k-1]
        deriv[j, k+1] = 2basis[j, k] + 2nodes[j] * deriv[j, k] - deriv[j, k-1]
    end
    return basis, deriv
end

"""Evaluate `Σ_k c[k+1] T_k(ξ)` by Clenshaw recurrence."""
function clenshaw(c::AbstractVector, ξ)
    b1 = zero(c[1] * ξ)
    b2 = b1
    for k in length(c):-1:2
        b1, b2 = c[k] + 2ξ * b1 - b2, b1
    end
    return c[1] + ξ * b1 - b2
end
