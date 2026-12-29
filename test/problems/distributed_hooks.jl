using CoolPDLP
using LinearAlgebra
using SparseArrays
using Test

# Stand in for another worker by overriding the result of a collective.
Base.@kwdef struct HookTestLP{T, P <: MILP{T}} <: AbstractMILP{T}
    inner::P
    force_crossed::Bool = false
    force_unbounded_m0::Bool = false
    force_elapsed::Union{Nothing, Float64} = nothing
    force_restart::Union{Nothing, Bool} = nothing
    force_restart_from_avg::Union{Nothing, Bool} = nothing
    force_restart_mask::Union{Nothing, Vector{Bool}} = nothing
    inner_product_shift::Float64 = 0.0
    force_terminate::Union{Nothing, Bool} = nothing
end

for f in (
        :nbvar, :nbcons, :objective_vector, :objective_constant, :variable_lower,
        :variable_upper, :constraint_lower, :constraint_upper,
    )
    @eval CoolPDLP.$f(p::HookTestLP) = CoolPDLP.$f(p.inner)
end
CoolPDLP.mul_A!(out, p::HookTestLP, x) = CoolPDLP.mul_A!(out, p.inner, x)
CoolPDLP.mul_At!(out, p::HookTestLP, y) = CoolPDLP.mul_At!(out, p.inner, y)

function CoolPDLP.primal_inner_product!!(dest, Δx, At_Δy, p::HookTestLP)
    base = CoolPDLP.colsum!!(dest, @. At_Δy = Δx * At_Δy)
    return CoolPDLP.batched_apply!!(+, base, base, p.inner_product_shift)
end

function CoolPDLP.sync_elapsed_time(elapsed, p::HookTestLP)
    return something(p.force_elapsed, elapsed)
end

CoolPDLP.sync_any(cond::Bool, p::HookTestLP) = p.force_crossed ? true : cond
function CoolPDLP.sync_any(cond::AbstractVector{Bool}, p::HookTestLP)
    p.force_crossed && fill!(cond, true)
    return cond
end

CoolPDLP.sync_all(ok::Bool, p::HookTestLP) = p.force_unbounded_m0 ? false : ok

function CoolPDLP.sync_termination!(stats, must_terminate::Bool, p::HookTestLP)
    return something(p.force_terminate, must_terminate)
end

function CoolPDLP.sync_restart!(do_r, rfa::Bool, p::HookTestLP)
    return (something(p.force_restart, do_r), something(p.force_restart_from_avg, rfa))
end

function CoolPDLP.sync_restart!(do_r, rfa::AbstractVector{Bool}, p::HookTestLP)
    fm = p.force_restart_mask
    !isnothing(fm) && copyto!(rfa, fm)
    return (do_r, rfa)
end

@testset "Distributed hooks" begin
    A = sparse([1.0 1.0; 1.0 -1.0])
    m = MILP(; A, c = [-1.0, -2.0], lv = [0.0, 0.0], uv = [2.0, 2.0], lc = [-Inf, -1.0], uc = [3.0, 1.0])
    m_b = MILP(; A, c = [-1.0 -2.0; -2.0 -1.0], lv = [0.0, 0.0], uv = [2.0, 2.0], lc = [-Inf, -1.0], uc = [3.0, 1.0])
    algo_h = HPDLP(; infeasibility_tol = nothing, show_progress = false)

    @testset "primal_inner_product!!" begin
        p_base = HookTestLP(; inner = m)
        p_shift = HookTestLP(; inner = m, inner_product_shift = 5.0)
        st_b = CoolPDLP.initialize(p_base, CoolPDLP.PrimalDualSolution(p_base), algo_h; starting_time = time())
        st_s = CoolPDLP.initialize(p_shift, CoolPDLP.PrimalDualSolution(p_shift), algo_h; starting_time = time())
        z = CoolPDLP.PrimalDualSolution([0.5, 0.5], [0.25, -0.25])
        Tz = CoolPDLP.PrimalDualSolution([1.0, 0.25], [0.5, 0.0])
        fp_base = CoolPDLP.fixed_point_error!!(zero(Float64), st_b.scratch, z, Tz, p_base, st_b.step_sizes)
        fp_shift = CoolPDLP.fixed_point_error!!(zero(Float64), st_s.scratch, z, Tz, p_shift, st_s.step_sizes)
        η = st_b.step_sizes.η
        @test fp_shift ≈ sqrt(fp_base^2 + 2 * η * 5.0) rtol = 1.0e-12

        # Each column gets its own inner product, including the contribution from the other worker.
        p_b = HookTestLP(; inner = m_b, inner_product_shift = 5.0)
        dest = zeros(2)
        Δx = [1.0 2.0; 3.0 4.0]
        At_Δy = [2.0 1.0; 1.0 -1.0]
        @test CoolPDLP.primal_inner_product!!(dest, Δx, At_Δy, p_b) === dest
        @test dest == [10.0, 3.0]
    end

    @testset "sync_any" begin
        _, st = solve(HookTestLP(; inner = m, force_crossed = true), algo_h)
        @test CoolPDLP.termination_status(st) == CoolPDLP.MOI.INFEASIBLE
    end

    @testset "sync_elapsed_time" begin
        algo = PDHG(;
            termination_reltol = 1.0e-12, infeasibility_tol = nothing,
            check_every = 5, time_limit = 1.0, max_kkt_passes = 5000, show_progress = false,
        )
        _, st = solve(HookTestLP(; inner = m, force_elapsed = 10.0), algo)
        @test CoolPDLP.termination_status(st) == CoolPDLP.MOI.TIME_LIMIT
    end

    @testset "sync_all" begin
        m0 = MILP(; A = spzeros(0, 2), c = [1.0, -2.0], lv = [0.0, 0.0], uv = [3.0, 4.0], lc = Float64[], uc = Float64[])
        p = HookTestLP(; inner = m0, force_unbounded_m0 = true)
        st0 = CoolPDLP.initialize(p, CoolPDLP.PrimalDualSolution(p), algo_h; starting_time = time())
        @test !CoolPDLP.try_solve_noconstraints!(st0, p, algo_h)
        algo = PDHG(;
            termination_reltol = 1.0e-12, infeasibility_tol = nothing,
            check_every = 5, max_kkt_passes = 20, show_progress = false,
        )
        _, st = solve(p, algo)
        @test st.kkt_passes > 0
    end

    @testset "sync_termination!" begin
        algo = PDHG(;
            termination_reltol = 1.0e-15, infeasibility_tol = nothing,
            check_every = 10, max_kkt_passes = 5000, show_progress = false,
        )
        _, st = solve(HookTestLP(; inner = m, force_terminate = true), algo)
        @test st.kkt_passes <= 20
    end

    @testset "sync_restart!" begin
        algo_pdlp = PDLP(;
            termination_reltol = 1.0e-8, infeasibility_tol = nothing,
            check_every = 10, max_kkt_passes = 5000, show_progress = false,
        )
        for forced in (false, true)
            p = HookTestLP(; inner = m, force_restart = !forced, force_restart_from_avg = forced)
            st = CoolPDLP.initialize(p, CoolPDLP.PrimalDualSolution(p), algo_pdlp; starting_time = time())
            st.restart_stats.restart_from_avg = !forced
            @test CoolPDLP.restart_check!(st, p, algo_pdlp) === !forced
            @test st.restart_stats.restart_from_avg === forced
        end

        # default hook accepts per-instance restart masks
        mask_d = Bool[true, false]
        mask_a = Bool[false, true]
        @test CoolPDLP.sync_restart!(mask_d, mask_a, m) === (mask_d, mask_a)

        forced_mask = Bool[true, false]
        p_b = HookTestLP(; inner = m_b, force_restart_mask = forced_mask)
        st_b = CoolPDLP.initialize(p_b, CoolPDLP.PrimalDualSolution(p_b), algo_pdlp; starting_time = time())
        st_b.restart_stats.restart_from_avg .= Bool[false, true]
        CoolPDLP.restart_check!(st_b, p_b, algo_pdlp)
        @test collect(st_b.restart_stats.restart_from_avg) == forced_mask
    end
end
