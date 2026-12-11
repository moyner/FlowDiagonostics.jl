const DEFAULT_MAX_TOF = 100 * 365.25 * 86400.0

# Include both orientations of each face, and every diagonal, in the
# structural pattern. Moving completions only changes numerical entries.
struct FlowDiagnosticsGrid
    neighbors::Matrix{Int}
    diagonal::Vector{Int}
    left_to_right::Vector{Int}
    right_to_left::Vector{Int}
end

function FlowDiagnosticsGrid(N, nc)
    size(N, 1) == 2 || throw(DimensionMismatch("Expected two cells per face"))
    left, right = eachrow(N)
    for (l, r) in zip(left, right)
        1 <= l <= nc && 1 <= r <= nc && l != r ||
            throw(ArgumentError("Invalid internal face between cells $l and $r"))
    end
    cells = 1:nc
    pattern = sparse(vcat(cells, right, left), vcat(cells, left, right),
        ones(nc + 2length(left)), nc, nc)
    rows = rowvals(pattern)
    entry(row, col) = searchsortedfirst(rows, row, pattern.colptr[col],
        pattern.colptr[col + 1] - 1, Base.Order.Forward)
    grid = FlowDiagnosticsGrid(Matrix(N), [entry(c, c) for c in cells],
        [entry(r, l) for (l, r) in zip(left, right)],
        [entry(l, r) for (l, r) in zip(left, right)])
    return grid, pattern
end

mutable struct PreparedDirection
    matrix::SparseMatrixCSC{Float64, Int}
    factorization
    inlet::Vector{Float64}
    reachable::BitVector
    queue::Vector{Int}
end

function PreparedDirection(matrix)
    nc = size(matrix, 1)
    queue = Int[]
    sizehint!(queue, nc)
    return PreparedDirection(matrix, nothing, zeros(nc), falses(nc), queue)
end

"""Grid, factorization, and solve buffers for repeated flow diagnostics. Use one per task."""
mutable struct PreparedFlowDiagnostics
    setup::FlowDiagnosticsSetup
    forces
    grid::FlowDiagnosticsGrid
    solver::Symbol
    forward::PreparedDirection
    backward::PreparedDirection
    injector_cells::Dict{Symbol, Vector{Int}}
    producer_cells::Dict{Symbol, Vector{Int}}
    inferred_rate::Vector{Float64}
    inlet_counts::Vector{Int}
    outlet_counts::Vector{Int}
    rhs::Vector{Float64}
    concentration::Vector{Float64}
    result::FlowDiagnosticsResult
    available_outputs::Vector{Vector{Float64}}
end

"""
    prepare_flow_diagnostics(setup; forces=nothing, solver=:direct)

Prepare both directions for repeated solves. The direct solver supports
refactorization on a fixed grid through [`update_flow_diagnostics!`](@ref).
The reordered solver builds a new graph ordering when the flow is updated.
"""
function prepare_flow_diagnostics(setup::FlowDiagnosticsSetup;
        forces = nothing, solver::Symbol = :direct)
    solver in (:direct, :reordered) || throw(ArgumentError("solver must be :direct or :reordered"))
    nc = length(setup.pore_volume)
    nc > 0 || throw(ArgumentError("Expected at least one reservoir cell"))
    grid, pattern = FlowDiagnosticsGrid(setup.N, nc)
    workspace = PreparedFlowDiagnostics(setup, forces, grid, solver, PreparedDirection(pattern),
        PreparedDirection(copy(pattern)), Dict(), Dict(), zeros(nc), zeros(Int, nc),
        zeros(Int, nc), zeros(nc), zeros(nc), FlowDiagnosticsResult(nc),
        Vector{Float64}[])
    return update_flow_diagnostics!(workspace, setup; forces)
end

"""
    update_flow_diagnostics!(workspace, setup=workspace.setup; forces=nothing)

Update face fluxes, pore volumes, sources, and wells on the same grid. The
direct solver reuses the sparse matrix structure and symbolic LU. Call this
after mutating any inputs. If supplied, `forces` reclassifies the wells and
infers their rates from the fixed flow field. Use a new pressure solve to
compute the flow field for a changed operating scenario.
"""
function update_flow_diagnostics!(workspace::PreparedFlowDiagnostics,
        setup::FlowDiagnosticsSetup = workspace.setup; forces = nothing)
    nc = length(workspace.rhs)
    grid = workspace.grid
    grid.neighbors == setup.N && length(setup.pore_volume) == nc ||
        throw(ArgumentError("A flow diagnostics workspace requires the same grid"))
    length(setup.q) == size(grid.neighbors, 2) ||
        throw(DimensionMismatch("Expected one flux per internal face"))
    all(isfinite, setup.q) || throw(ArgumentError("Face fluxes must be finite"))
    all(pv -> isfinite(pv) && pv >= 0, setup.pore_volume) ||
        throw(ArgumentError("Pore volumes must be finite and nonnegative"))

    remaining = workspace.inferred_rate
    in_counts, out_counts = workspace.inlet_counts, workspace.outlet_counts
    inflow, outflow = workspace.forward.inlet, workspace.backward.inlet
    fill!(remaining, 0.0)
    fill!(in_counts, 0)
    fill!(out_counts, 0)
    fill!(inflow, 0.0)
    fill!(outflow, 0.0)
    empty!(workspace.injector_cells)
    empty!(workspace.producer_cells)
    for face in eachindex(setup.q)
        q = setup.q[face]
        remaining[grid.neighbors[1, face]] += q
        remaining[grid.neighbors[2, face]] -= q
    end
    for (name, (cell, rate)) in setup.source_rates
        haskey(setup.well_cells, name) && throw(ArgumentError("Duplicate source and well name $name"))
        add_completion_rate!(inflow, outflow, remaining, cell, rate)
    end
    for (name, cells) in setup.well_cells
        rates = well_perforation_rates(setup, forces, name)
        if isnothing(rates)
            direction = well_direction(setup, forces, name)
            if direction == :injector
                workspace.injector_cells[name] = cells
                counts = in_counts
            elseif direction == :producer
                workspace.producer_cells[name] = cells
                counts = out_counts
            else
                continue
            end
            mask = well_mask(forces, name)
            for (i, cell) in enumerate(cells)
                if completion_is_open(mask, i)
                    counts[cell] += 1
                end
            end
        else
            length(rates) == length(cells) ||
                throw(DimensionMismatch("One rate is required per completion of $name"))
            for (cell, rate) in zip(cells, rates)
                add_completion_rate!(inflow, outflow, remaining, cell, rate)
            end
            any(>(0), rates) && (workspace.injector_cells[name] = cells)
            any(<(0), rates) && (workspace.producer_cells[name] = cells)
        end
    end
    for cell in eachindex(remaining)
        rate = remaining[cell]
        if rate > 0 && in_counts[cell] > 0
            inflow[cell] += rate
            remaining[cell] = rate / in_counts[cell]
        elseif rate < 0 && out_counts[cell] > 0
            outflow[cell] -= rate
            remaining[cell] = rate / out_counts[cell]
        else
            remaining[cell] = 0.0
        end
    end
    prepare_direction!(workspace.forward, grid, setup.q, workspace.solver, false)
    prepare_direction!(workspace.backward, grid, setup.q, workspace.solver, true)
    workspace.setup = setup
    workspace.forces = forces
    return workspace
end

function add_completion_rate!(inflow, outflow, remaining, cell, rate)
    isfinite(rate) || throw(ArgumentError("Completion rates must be finite"))
    remaining[cell] -= rate
    inflow[cell] += max(rate, 0.0)
    outflow[cell] += max(-rate, 0.0)
    return nothing
end

well_perforation_rates(setup, ::Nothing, name) = get(setup.perforation_rates, name, nothing)
well_perforation_rates(setup, forces, name) = nothing

well_direction(setup, ::Nothing, name) = get(setup.well_directions, name, :disabled)
well_direction(setup, forces, name) = control_direction(get_well_control(forces, name))

function prepare_direction!(direction, grid, flux, solver, reverse_flow)
    matrix = direction.matrix
    values = nonzeros(matrix)
    fill!(values, 0.0)
    for face in eachindex(flux)
        q = reverse_flow ? -flux[face] : flux[face]
        if q > 0
            values[grid.left_to_right[face]] -= q
        elseif q < 0
            values[grid.right_to_left[face]] += q
        end
    end
    mark_reachable!(direction)
    rows = rowvals(matrix)
    reachable = direction.reachable
    for cell in eachindex(reachable)
        values[grid.diagonal[cell]] = reachable[cell] ? direction.inlet[cell] : 1.0
    end
    # Incoming flux plus external inflow gives the upwind discretization
    # of v·∇. For balanced flow this equals outgoing flux plus the sink.
    for col in eachindex(reachable)
        for entry in nzrange(matrix, col)
            row = rows[entry]
            if row != col
                if reachable[row]
                    values[grid.diagonal[row]] -= values[entry]
                end
                if !(reachable[row] && reachable[col])
                    values[entry] = 0.0
                end
            end
        end
    end
    if solver == :direct
        if isnothing(direction.factorization)
            direction.factorization = lu(matrix)
        else
            lu!(direction.factorization, matrix)
        end
    else
        cells = collect(eachindex(reachable))
        direction.factorization = prepare_reordered(matrix, cells, cells)
    end
    return direction
end

function mark_reachable!(direction)
    reachable, queue = direction.reachable, direction.queue
    empty!(queue)
    for cell in eachindex(reachable)
        reachable[cell] = direction.inlet[cell] > 0
        reachable[cell] && push!(queue, cell)
    end
    matrix = direction.matrix
    rows, values = rowvals(matrix), nonzeros(matrix)
    first_item = 1
    while first_item <= length(queue)
        cell = queue[first_item]
        first_item += 1
        for entry in nzrange(matrix, cell)
            neighbor = rows[entry]
            if values[entry] < 0 && !reachable[neighbor]
                reachable[neighbor] = true
                push!(queue, neighbor)
            end
        end
    end
    return reachable
end

solve_reduced!(out, factor, rhs) = ldiv!(out, factor, rhs)

"""
    solve_flow_diagnostics(setup_or_workspace; compute_tracers=true,
        compute_well_tof=false, perforation_tracers=nothing, max_tof=DEFAULT_MAX_TOF)

Return an owned snapshot with cell-average forward and backward TOF. Tracers
are weighted by connection volume rates. With `compute_well_tof=true`,
each conditional TOF is the first tracer moment divided by concentration.
Unreached cells receive `max_tof`. Set `perforation_tracers` to `:all`,
a well name or a collection of names to include individual completions.
"""
function solve_flow_diagnostics(setup::FlowDiagnosticsSetup;
        solver::Symbol = :direct, forces = nothing, kwargs...)
    workspace = prepare_flow_diagnostics(setup; solver, forces)
    return solve_flow_diagnostics!(workspace; kwargs...)
end

function solve_flow_diagnostics(workspace::PreparedFlowDiagnostics; kwargs...)
    return deepcopy(solve_flow_diagnostics!(workspace; kwargs...))
end

"""
    solve_flow_diagnostics!(workspace; kwargs...)

Solve using the prepared matrices and reusable output buffers. The return
value belongs to the workspace and is overwritten on the next solve.
Use [`solve_flow_diagnostics`](@ref) to keep a snapshot.
"""
function solve_flow_diagnostics!(workspace::PreparedFlowDiagnostics;
        compute_tracers::Bool = true, compute_well_tof::Bool = false,
        perforation_tracers = nothing, max_tof::Real = DEFAULT_MAX_TOF)
    max_tof >= 0 || throw(ArgumentError("max_tof must be nonnegative"))
    setup = workspace.setup
    validate_perforation_selection(perforation_tracers, setup.well_cells)
    result = workspace.result
    for outputs in (result.forward_tof_by_well, result.backward_tof_by_well,
            result.injector_tracers, result.producer_tracers)
        append!(workspace.available_outputs, values(outputs))
        empty!(outputs)
    end
    compute_direction_diagnostics!(workspace, workspace.forward, result.forward_tof,
        result.injector_tracers, result.forward_tof_by_well, workspace.injector_cells,
        workspace.forces, 1, compute_tracers, compute_well_tof, perforation_tracers, Float64(max_tof))
    compute_direction_diagnostics!(workspace, workspace.backward, result.backward_tof,
        result.producer_tracers, result.backward_tof_by_well, workspace.producer_cells,
        workspace.forces, -1, compute_tracers, compute_well_tof, perforation_tracers, Float64(max_tof))
    return result
end

function validate_perforation_selection(option, wells)
    (isnothing(option) || option == :all) && return nothing
    names = option isa Symbol ? (option,) : option
    if !(names isa AbstractVector || names isa Tuple)
        throw(ArgumentError("perforation_tracers must be a well name, collection, :all, or nothing"))
    end
    for name in names
        haskey(wells, name) || throw(ArgumentError("Unknown well $name"))
    end
    return nothing
end

function wants_perforation_tracers(option, name)
    return option == :all || option == name ||
        ((option isa AbstractVector || option isa Tuple) && name in option)
end

function output_buffer!(workspace, outputs, name)
    haskey(outputs, name) && throw(ArgumentError("Duplicate tracer name $name"))
    pool = workspace.available_outputs
    buffer = isempty(pool) ? similar(workspace.rhs) : pop!(pool)
    outputs[name] = buffer
    return buffer
end

function compute_direction_diagnostics!(workspace, direction, tof, tracers, well_tof,
        wells, forces, sign, compute_tracers, compute_well_tof, option, max_tof)
    setup = workspace.setup
    pv, rhs = setup.pore_volume, workspace.rhs
    reachable = direction.reachable
    @. rhs = ifelse(reachable, pv, 0.0)
    solve_reduced!(tof, direction.factorization, rhs)
    @. tof = ifelse(reachable, max(tof, 0.0), max_tof)
    (compute_tracers || compute_well_tof) || return nothing

    for (name, (cell, rate)) in setup.source_rates
        if sign * rate > 0
            fill!(rhs, 0.0)
            rhs[cell] = sign * rate
            compute_tracer!(workspace, direction, tracers, well_tof, name,
                compute_tracers, compute_well_tof, max_tof)
        end
    end
    for (name, cells) in wells
        rates = well_perforation_rates(setup, forces, name)
        mask = well_mask(forces, name)
        fill!(rhs, 0.0)
        for (i, cell) in enumerate(cells)
            rate = completion_rate(rates, mask, workspace.inferred_rate, i, cell)
            rhs[cell] += max(sign * rate, 0.0)
        end
        compute_tracer!(workspace, direction, tracers, well_tof, name,
            compute_tracers, compute_well_tof, max_tof)
        if compute_tracers && wants_perforation_tracers(option, name)
            for (i, cell) in enumerate(cells)
                fill!(rhs, 0.0)
                rate = completion_rate(rates, mask, workspace.inferred_rate, i, cell)
                rhs[cell] = max(sign * rate, 0.0)
                key = Symbol(name, :_perf_, i)
                haskey(setup.well_cells, key) && throw(ArgumentError("Duplicate tracer name $key"))
                c = output_buffer!(workspace, tracers, key)
                solve_reduced!(c, direction.factorization, rhs)
                @. c = clamp(c, 0.0, 1.0)
            end
        end
    end
    return nothing
end

function completion_rate(rates, mask, inferred, i, cell)
    if !isnothing(rates)
        return rates[i]
    end
    return completion_is_open(mask, i) ? inferred[cell] : 0.0
end

function compute_tracer!(workspace, direction, tracers, well_tof, name,
        compute_tracers, compute_well_tof, max_tof)
    c = compute_tracers ? output_buffer!(workspace, tracers, name) : workspace.concentration
    rhs = workspace.rhs
    solve_reduced!(c, direction.factorization, rhs)
    @. c = clamp(c, 0.0, 1.0)
    if compute_well_tof
        @. rhs = workspace.setup.pore_volume * c
        # Inactive rows are identities and have zero concentration.
        times = output_buffer!(workspace, well_tof, name)
        solve_reduced!(times, direction.factorization, rhs)
        for cell in eachindex(times)
            times[cell] = c[cell] > 0 ? max(times[cell], 0.0) / c[cell] : max_tof
        end
    end
    return nothing
end
