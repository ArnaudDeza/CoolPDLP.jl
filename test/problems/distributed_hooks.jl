using CoolPDLP
using LinearAlgebra
using SparseArrays
using Test

struct BehavioralHookLP{
        T,
        P <: CoolPDLP.MILP{T},
        FE <: Union{Nothing, Float64},
        FR <: Union{Nothing, Bool},
        FM <: Union{Nothing, Vector{Bool}},
        FT <: Union{Nothing, Bool},
    } <: CoolPDLP.AbstractMILP{T}
    inner::P
    force_crossed::Bool
    force_unbounded_m0::Bool
    force_elapsed::FE
    force_restart_from_avg::FR
    force_restart_mask::FM
    force_inner_product_shift::Float64
    force_terminate::FT
end

function BehavioralHookLP(
        m::CoolPDLP.MILP{T};
        force_crossed::Bool = false,
        force_unbounded_m0::Bool = false,
        force_elapsed::FE = nothing,
        force_restart_from_avg::FR = nothing,
        force_restart_mask::FM = nothing,
        force_inner_product_shift::Float64 = 0.0,
        force_terminate::FT = nothing,
    ) where {
        T,
        FE <: Union{Nothing, Float64},
        FR <: Union{Nothing, Bool},
        FM <: Union{Nothing, Vector{Bool}},
        FT <: Union{Nothing, Bool},
    }
    return BehavioralHookLP{T, typeof(m), FE, FR, FM, FT}(
        m,
        force_crossed,
        force_unbounded_m0,
        force_elapsed,
        force_restart_from_avg,
        force_restart_mask,
        force_inner_product_shift,
        force_terminate,
    )
end

CoolPDLP.nbvar(p::BehavioralHookLP) = CoolPDLP.nbvar(p.inner)
CoolPDLP.nbcons(p::BehavioralHookLP) = CoolPDLP.nbcons(p.inner)
CoolPDLP.objective_vector(p::BehavioralHookLP) = CoolPDLP.objective_vector(p.inner)
CoolPDLP.objective_constant(p::BehavioralHookLP) = CoolPDLP.objective_constant(p.inner)
CoolPDLP.variable_lower(p::BehavioralHookLP) = CoolPDLP.variable_lower(p.inner)
CoolPDLP.variable_upper(p::BehavioralHookLP) = CoolPDLP.variable_upper(p.inner)
CoolPDLP.constraint_lower(p::BehavioralHookLP) = CoolPDLP.constraint_lower(p.inner)
CoolPDLP.constraint_upper(p::BehavioralHookLP) = CoolPDLP.constraint_upper(p.inner)
CoolPDLP.mul_A!(out, p::BehavioralHookLP, x) = CoolPDLP.mul_A!(out, p.inner, x)
CoolPDLP.mul_At!(out, p::BehavioralHookLP, y) = CoolPDLP.mul_At!(out, p.inner, y)

function CoolPDLP.primal_inner_product!!(dest, Δx, At_Δy, p::BehavioralHookLP)
    base = CoolPDLP.colsum!!(dest, @. At_Δy = Δx * At_Δy)
    return base + p.force_inner_product_shift
end

function CoolPDLP.elapsed_time(t0, p::BehavioralHookLP)
    fe = p.force_elapsed
    return isnothing(fe) ? (CoolPDLP.current_time() - t0) : fe
end

CoolPDLP.sync_any(cond::Bool, p::BehavioralHookLP) = p.force_crossed ? true : cond
function CoolPDLP.sync_any(cond::AbstractVector{Bool}, p::BehavioralHookLP)
    if p.force_crossed
        fill!(cond, true)
    end
    return cond
end

CoolPDLP.sync_all(ok::Bool, p::BehavioralHookLP) = p.force_unbounded_m0 ? false : ok

function CoolPDLP.sync_termination!(stats, must_terminate::Bool, p::BehavioralHookLP)
    ft = p.force_terminate
    return isnothing(ft) ? must_terminate : ft
end

function CoolPDLP.sync_restart!(do_r::Bool, rfa::Bool, p::BehavioralHookLP)
    fr = p.force_restart_from_avg
    new_rfa = isnothing(fr) ? rfa : fr
    return (do_r, new_rfa)
end

function CoolPDLP.sync_restart!(do_r::Bool, rfa::AbstractVector{Bool}, p::BehavioralHookLP)
    fm = p.force_restart_mask
    if !isnothing(fm)
        copyto!(rfa, fm)
    end
    return (do_r, rfa)
end

@testset "Distributed hooks: behavioral semantics & docstrings" begin
    # 1. Existing docstrings stayed attached to their original functions; all 6 new hooks documented
    @test occursin("fixed_point_error!!", string(@doc CoolPDLP.fixed_point_error!!))
    @test occursin("primal_inner_product!!", string(@doc CoolPDLP.primal_inner_product!!))
    @test occursin("update_time_elapsed!", string(@doc CoolPDLP.update_time_elapsed!))
    @test occursin("elapsed_time", string(@doc CoolPDLP.elapsed_time))
    @test occursin("sync_any", string(@doc CoolPDLP.sync_any))
    @test occursin("sync_all", string(@doc CoolPDLP.sync_all))
    @test occursin("sync_termination!", string(@doc CoolPDLP.sync_termination!))
    @test occursin("sync_restart!", string(@doc CoolPDLP.sync_restart!))

    A = sparse([1.0 1.0; 1.0 -1.0])
    m = MILP(; A, c = [-1.0, -2.0], lv = [0.0, 0.0], uv = [2.0, 2.0], lc = [-Inf, -1.0], uc = [3.0, 1.0])

    # 2. primal_inner_product!!: shifted inner product updates fixed_point_error!! analytically
    algo_h = HPDLP(; infeasibility_tol = nothing, show_progress = false)
    p_base = BehavioralHookLP(m)
    p_shift = BehavioralHookLP(m; force_inner_product_shift = 5.0)
    st_b = CoolPDLP.initialize(p_base, CoolPDLP.PrimalDualSolution(p_base), algo_h; starting_time = time())
    st_s = CoolPDLP.initialize(p_shift, CoolPDLP.PrimalDualSolution(p_shift), algo_h; starting_time = time())
    z = CoolPDLP.PrimalDualSolution([0.5, 0.5], [0.25, -0.25])
    Tz = CoolPDLP.PrimalDualSolution([1.0, 0.25], [0.5, 0.0])
    fp_base = CoolPDLP.fixed_point_error!!(zero(Float64), st_b.scratch, z, Tz, p_base, st_b.step_sizes)
    fp_shift = CoolPDLP.fixed_point_error!!(zero(Float64), st_s.scratch, z, Tz, p_shift, st_s.step_sizes)
    η = st_b.step_sizes.η
    @test fp_shift ≈ sqrt(fp_base^2 + 2 * η * 5.0) rtol = 1.0e-12

    # 3. sync_any: remote crossed-bound signal forces MOI.INFEASIBLE on an otherwise feasible block
    p_cross = BehavioralHookLP(m; force_crossed = true)
    _, st_cross = solve(p_cross, algo_h)
    @test CoolPDLP.termination_status(st_cross) == CoolPDLP.MOI.INFEASIBLE

    # 4. elapsed_time: synchronized elapsed time exceeding time_limit forces MOI.TIME_LIMIT
    p_tl = BehavioralHookLP(m; force_elapsed = 10.0)
    _, st_tl = solve(
        p_tl,
        PDHG(;
            termination_reltol = 1.0e-12,
            infeasibility_tol = nothing,
            check_every = 5,
            time_limit = 1.0,
            max_kkt_passes = 5000,
            show_progress = false,
        ),
    )
    @test CoolPDLP.termination_status(st_tl) == CoolPDLP.MOI.TIME_LIMIT

    # 5. sync_all: returning false blocks early m == 0 shortcut both directly and inside solve
    m0 = MILP(; A = spzeros(0, 2), c = [1.0, -2.0], lv = [0.0, 0.0], uv = [3.0, 4.0], lc = Float64[], uc = Float64[])
    p_m0_block = BehavioralHookLP(m0; force_unbounded_m0 = true)
    st0 = CoolPDLP.initialize(p_m0_block, CoolPDLP.PrimalDualSolution(p_m0_block), algo_h; starting_time = time())
    @test CoolPDLP.try_solve_noconstraints!(st0, p_m0_block, algo_h) == false
    _, st_m0 = solve(
        p_m0_block,
        PDHG(;
            termination_reltol = 1.0e-12,
            infeasibility_tol = nothing,
            check_every = 5,
            max_kkt_passes = 20,
            show_progress = false,
        ),
    )
    @test st_m0.kkt_passes > 0

    # 6. sync_termination!: overriding must_terminate stops immediately on the first check
    p_stop = BehavioralHookLP(m; force_terminate = true)
    _, st_stop = solve(
        p_stop,
        PDHG(;
            termination_reltol = 1.0e-15,
            infeasibility_tol = nothing,
            check_every = 10,
            max_kkt_passes = 5000,
            show_progress = false,
        ),
    )
    @test st_stop.kkt_passes <= 20

    # 7. sync_restart! MUST update scalar restart_stats.restart_from_avg (both true and false)
    algo_pdlp = PDLP(;
        termination_reltol = 1.0e-8,
        infeasibility_tol = nothing,
        check_every = 10,
        max_kkt_passes = 5000,
        show_progress = false,
    )
    for forced in (false, true)
        p_r = BehavioralHookLP(m; force_restart_from_avg = forced)
        st_r = CoolPDLP.initialize(p_r, CoolPDLP.PrimalDualSolution(p_r), algo_pdlp; starting_time = time())
        st_r.restart_stats.restart_from_avg = !forced
        CoolPDLP.restart_check!(st_r, p_r, algo_pdlp)
        @test st_r.restart_stats.restart_from_avg === forced
    end

    # 8. sync_restart! MUST update batched restart_stats.restart_from_avg mask
    m_b = MILP(; A, c = [-1.0 -2.0; -2.0 -1.0], lv = [0.0, 0.0], uv = [2.0, 2.0], lc = [-Inf, -1.0], uc = [3.0, 1.0])
    forced_mask = Bool[true, false]
    p_rb = BehavioralHookLP(m_b; force_restart_mask = forced_mask)
    st_rb = CoolPDLP.initialize(p_rb, CoolPDLP.PrimalDualSolution(p_rb), algo_pdlp; starting_time = time())
    st_rb.restart_stats.restart_from_avg .= Bool[false, true]
    CoolPDLP.restart_check!(st_rb, p_rb, algo_pdlp)
    @test collect(st_rb.restart_stats.restart_from_avg) == forced_mask
end
