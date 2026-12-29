using CoolPDLP
using Distributed: @everywhere, Future, addprocs, remotecall, rmprocs
using KernelAbstractions: KernelAbstractions, CPU
using LinearAlgebra
import MathOptInterface as MOI
using SparseArrays
using Test

# Only the sparse matrix is distributed. The driver owns the PDLP iterates.
struct ColumnBlocks <: AbstractMatrix{Float64}
    pids::Vector{Int}
    columns::Vector{UnitRange{Int}}
    blocks::Vector{Future}
    dims::Tuple{Int, Int}
    transposed::Bool
end

Base.size(A::ColumnBlocks) = A.transposed ? reverse(A.dims) : A.dims
Base.transpose(A::ColumnBlocks) = ColumnBlocks(A.pids, A.columns, A.blocks, A.dims, !A.transposed)
KernelAbstractions.get_backend(::ColumnBlocks) = CPU()

function LinearAlgebra.mul!(
        y::AbstractVector, A::ColumnBlocks, x::AbstractVector, α::Number, β::Number
    )
    products = map(A.pids, A.columns, A.blocks) do pid, cols, block
        input = A.transposed ? x : x[cols]
        remotecall(pid, block, input, A.transposed) do ref, v, transposed
            B = fetch(ref)
            return (transposed ? transpose(B) : B) * v
        end
    end
    # A x sums contributions to the same rows. Aᵀ x gives disjoint column ranges.
    z = reduce(A.transposed ? vcat : +, fetch.(products))
    if iszero(β)
        @. y = α * z
    else
        @. y = α * z + β * y
    end
    return y
end

@testset "PDLP with a column-partitioned sparse matrix" begin
    pids = addprocs(2; exeflags = `--threads=1 --startup-file=no`)
    try
        @everywhere pids using SparseArrays, LinearAlgebra
        A = sparse([1.0 1.0 0.0; 2.0 1.0 1.0])
        columns = [1:1, 2:3]
        blocks = [remotecall(identity, pid, A[:, cols]) for (pid, cols) in zip(pids, columns)]
        B = ColumnBlocks(pids, columns, blocks, size(A), false)
        @test B * [1.0, 2.0, 3.0] == [3.0, 7.0]
        @test transpose(B) * [1.0, 2.0] == [5.0, 3.0, 2.0]

        data = (;
            c = [-3.0, -2.0, -0.5], c0 = 2.25, lv = zeros(3), uv = fill(10.0, 3),
            lc = fill(-Inf, 2), uc = [4.0, 5.0],
        )
        explicit = MILP(; data..., A)
        distributed = MILP(; data..., A = B, At = transpose(B))
        algo = PDLP(; check_every = 10, termination_reltol = 1.0e-8, max_kkt_passes = 2000)
        for p in (explicit, distributed)
            state = initialize(p, PrimalDualSolution(p), algo; starting_time = time())
            solve!(state, p, algo)
            @test CoolPDLP.termination_status(state.stats) == MOI.OPTIMAL
            @test state.sol.x ≈ [1.0, 3.0, 0.0] atol = 1.0e-6
            @test state.sol.y ≈ [-1.0, -1.0] atol = 1.0e-6
            @test objective_value(state.sol.x, explicit) ≈ -6.75 atol = 1.0e-6
        end
    finally
        rmprocs(pids)
    end
end
