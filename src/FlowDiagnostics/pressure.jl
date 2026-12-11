"""
    flow_diagnostics_all_states(case::JutulCase, result::ReservoirSimResult; kwarg...)

Compute diagnostics for every reported state. Forces are selected at each step,
and the case parameters are reused when evaluating face fluxes. Returns a vector
of `FlowDiagnosticsResult` in the same order as `result.states`.
"""
function flow_diagnostics_all_states(case::JutulCase, result::ReservoirSimResult;
        compute_tracers::Bool = true, compute_well_tof::Bool = false,
        perforation_tracers = nothing,
        max_tof::Real = DEFAULT_MAX_TOF, solver::Symbol = :direct)
    diagnostics = Vector{FlowDiagnosticsResult}(undef, length(result.states))
    states, _, reports = Jutul.expand_to_ministeps(result.result)
    workspace = nothing
    for step in eachindex(states)
        flux = isnothing(workspace) ? nothing : workspace.setup.q
        pv = isnothing(workspace) ? nothing : workspace.setup.pore_volume
        setup = setup_from_state(case.model, states[step], case.parameters,
            forces_at_step(case.forces, reports[step]); flux, pore_volumes = pv)
        if isnothing(workspace)
            workspace = prepare_flow_diagnostics(setup; solver)
        else
            update_flow_diagnostics!(workspace, setup)
        end
        diagnostics[step] = solve_flow_diagnostics(workspace;
            compute_tracers, compute_well_tof, perforation_tracers, max_tof)
    end
    return diagnostics
end

function merged_pressure_initialization(model, state, parameters)
    if model isa MultiModel
        merged = Dict{Symbol, Any}()
        for name in keys(model.models)
            merged[name] = merged_pressure_initialization(model[name], state[name], parameters[name])
        end
        return merged
    end
    merged = Dict{Symbol, Any}()
    for (name, value) in pairs(parameters)
        merged[name] = value
    end
    for (name, value) in pairs(state)
        merged[name] = value
    end
    return merged
end

function immiscible_pressure_model(model)
    original = reservoir_model(model)
    if original.system isa ImmiscibleSystem
        return model
    end
    original.system isa SinglePhaseSystem ||
        throw(ArgumentError("Pressure diagnostics require a single-phase or immiscible model"))
    phases = get_phases(original.system)
    system = ImmiscibleSystem(phases;
        reference_densities = JutulDarcy.reference_densities(original.system))
    wells = Any[]
    if model isa MultiModel
        for submodel in values(model.models)
            if model_or_domain_is_well(submodel)
                push!(wells, submodel.data_domain)
            end
        end
    end
    surrogate = setup_reservoir_model(reservoir_domain(original), system;
        wells = wells, block_backend = false)
    target = reservoir_model(surrogate)
    for name in (:RelativePermeabilities, :CapillaryPressure,
            :PhaseMassDensities, :PhaseViscosities)
        if haskey(original.secondary_variables, name)
            target.secondary_variables[name] = original.secondary_variables[name]
        end
    end
    return surrogate
end

function ensure_pressure_saturations!(initial, case)
    reservoir_initial = initial
    reservoir_state = case.state0
    reservoir_parameters = case.parameters
    if case.model isa MultiModel
        reservoir_initial = initial[:Reservoir]
        reservoir_state = case.state0[:Reservoir]
        reservoir_parameters = case.parameters[:Reservoir]
    end
    if !haskey(reservoir_initial, :Saturations)
        original = reservoir_model(case.model)
        evaluated = Jutul.evaluate_all_secondary_variables(original,
            reservoir_state, reservoir_parameters)
        reservoir_initial[:Saturations] = evaluated[:Saturations]
    end
    return initial
end

"""
    solve_pressure_flow_diagnostics(case::JutulCase; dt=case.dt[step_index],
        step_index=1, compute_tracers=true, solver=:direct, kwarg...)

Solve one pressure step with JutulDarcy's sequential pressure formulation,
without requiring simulation results. The pressure model keeps the number of
phases and the reservoir's relative permeability, capillary, density and
viscosity definitions. Returns `(setup, diagnostics, pressure_state)`; the
velocity field is `setup.q` in m³/s, oriented by `setup.N`.
"""
function solve_pressure_flow_diagnostics(case::JutulCase;
        step_index::Int = 1, dt::Real = case.dt[step_index], solver::Symbol = :direct,
        pressure_linear_solver = missing, kwargs...)
    workspace = prepare_pressure_flow_diagnostics(case; solver, pressure_linear_solver)
    return solve_pressure_flow_diagnostics!(workspace; step_index, dt, kwargs...)
end

function solve_pressure_flow_diagnostics(model, state0, forces;
        dt::Real, parameters = setup_parameters(model), kwargs...)
    case = JutulCase(model, [Float64(dt)], forces; state0, parameters)
    return solve_pressure_flow_diagnostics(case; kwargs...)
end

mutable struct PressureFlowDiagnosticsWorkspace{C, S, I, P, F, T}
    case::C
    simulator::S
    initial_state::I
    parameters::P
    config::F
    solver::Symbol
    timestep::Vector{Float64}
    sources::Vector{T}
    well_indices::Dict{Symbol, Vector{Float64}}
    diagnostics::Union{Nothing, PreparedFlowDiagnostics}
end

"""
    prepare_pressure_flow_diagnostics(case; solver=:direct, pressure_linear_solver=missing)

Prepare a reusable sequential pressure simulator with frozen transport state.
The first scenario also initializes the diagnostic buffers. Use a reservoir
case without modeled wells to move, add, or remove rate-controlled
completions using `well_rates` in [`solve_pressure_flow_diagnostics!`](@ref).
The default pressure linear solver is Jutul's direct solver for coupled wells
and the sequential pressure solver's default for reservoir-only systems.
"""
function prepare_pressure_flow_diagnostics(case::JutulCase;
        solver::Symbol = :direct, pressure_linear_solver = missing)
    solver in (:direct, :reordered) || throw(ArgumentError("solver must be :direct or :reordered"))
    model = immiscible_pressure_model(case.model)
    pressure_model = JutulDarcy.Sequential.convert_to_sequential(model;
        pressure = true)
    initial = merged_pressure_initialization(model, case.state0, case.parameters)
    if model !== case.model
        ensure_pressure_saturations!(initial, case)
    end
    pressure_state0, pressure_parameters = Jutul.setup_state_and_parameters(
        pressure_model, initial)
    simulator = Jutul.Simulator(pressure_model; state0 = pressure_state0,
        parameters = pressure_parameters)
    nph = number_of_phases(reservoir_model(pressure_model).system)
    source = rate_source(1, 0.0, default_injection_fractions(nph))
    well_indices = Dict{Symbol, Vector{Float64}}()
    for name in keys(collect_well_cells(pressure_model))
        pressure_model[name] isa JutulDarcy.SimpleWellModel ||
            throw(ArgumentError("Sequential pressure diagnostics require simple modeled wells"))
        well_indices[name] = copy(pressure_parameters[name][:WellIndices])
    end
    config = Jutul.simulator_config(simulator; info_level = -1)
    if !ismissing(pressure_linear_solver)
        config[:linear_solver] = pressure_linear_solver
    elseif !isempty(well_indices)
        # Well control equations form a coupled system, including zero
        # diagonal entries for BHP control. Use a solver with pivoting.
        config[:linear_solver] = nothing
    end
    return PressureFlowDiagnosticsWorkspace(case, simulator, pressure_state0,
        pressure_parameters, config, solver, zeros(1), typeof(source)[], well_indices, nothing)
end

default_injection_fractions(nph) = ntuple(i -> i == 1 ? 1.0 : 0.0, nph)

function rate_source(cell, rate, fractions)
    return SourceTerm(Int(cell), Float64(rate);
        fractional_flow = fractions, type = JutulDarcy.VolumeSource)
end

function scenario_forces!(workspace, forces, well_rates, injection_fractions)
    model = workspace.simulator.model
    isempty(workspace.well_indices) ||
        throw(ArgumentError("well_rates requires a pressure workspace without modeled wells"))
    reservoir = reservoir_model(model)
    nc = number_of_cells(reservoir.data_domain)
    nph = number_of_phases(reservoir.system)
    fractions = isnothing(injection_fractions) ? default_injection_fractions(nph) :
        Tuple(Float64(f) for f in injection_fractions)
    length(fractions) == nph && all(>=(0.0), fractions) && sum(fractions) == 1 ||
        throw(ArgumentError("Provide one nonnegative injection fraction per phase, summing to one"))
    sources = workspace.sources
    empty!(sources)
    for completions in values(well_rates)
        for (cell, rate) in completions
            1 <= cell <= nc || throw(ArgumentError("Invalid completion cell $cell"))
            isfinite(rate) || throw(ArgumentError("Completion rates must be finite"))
            iszero(rate) || push!(sources, rate_source(cell, rate, fractions))
        end
    end
    original = get_reservoir_forces(forces)
    if !isnothing(original) && !isnothing(get(original, :sources, nothing))
        throw(ArgumentError("Include existing source terms in well_rates when changing completions"))
    end
    bc = isnothing(original) ? nothing : get(original, :bc, nothing)
    reservoir_forces = setup_forces(reservoir; sources, bc)
    return model isa MultiModel ? setup_forces(model; Reservoir = reservoir_forces) : reservoir_forces
end

function apply_pressure_well_masks!(workspace, forces)
    masked = forces
    for (name, original) in workspace.well_indices
        indices = workspace.parameters[name][:WellIndices]
        mask = well_mask(forces, name)
        if isnothing(mask)
            copyto!(indices, original)
        else
            @. indices = original * mask.values
            # Sequential pressure has separate reservoir and well cross
            # terms. Scaling WI applies the mask on both sides.
            if masked === forces
                masked = Dict{Symbol, Any}(pairs(forces))
            end
            masked[name] = merge(forces[name], (; mask = nothing))
        end
    end
    return masked
end

"""
    solve_pressure_flow_diagnostics!(workspace; step_index=1, dt, forces, well_rates=nothing, kwargs...)

Re-solve pressure from the original state and update diagnostics in place.
For reservoir-only scenarios, `well_rates` maps well names
to collections of `cell => rate` completions. Rates are in reservoir m³/s,
positive for injection. Supply a new map to move, add, or remove completions
without changing the pressure Jacobian structure. Set `injection_fractions`
for immiscible injection into multiple phases. Returned diagnostics,
fluxes and pore volumes are owned by the workspace.
"""
function solve_pressure_flow_diagnostics!(workspace::PressureFlowDiagnosticsWorkspace;
        step_index::Int = 1, dt::Real = workspace.case.dt[step_index],
        forces = forces_at_step(workspace.case.forces, step_index), well_rates = nothing,
        injection_fractions = nothing, info_level::Int = -1, kwargs...)
    isfinite(dt) && dt > 0 || throw(ArgumentError("The pressure timestep must be finite and positive"))
    model = workspace.simulator.model
    workspace.timestep[1] = dt
    pressure_forces = if isnothing(well_rates)
        apply_pressure_well_masks!(workspace, forces)
    else
        scenario_forces!(workspace, forces, well_rates, injection_fractions)
    end
    parameters = isempty(workspace.well_indices) ? nothing : workspace.parameters
    simulation = Jutul.simulate!(workspace.simulator, workspace.timestep;
        state0 = workspace.initial_state, parameters, forces = pressure_forces,
        config = workspace.config, info_level)
    states = simulation.states
    isempty(states) && error("Pressure solve did not return a state")
    pressure_state = states[end]
    prepared = workspace.diagnostics
    flux = isnothing(prepared) ? nothing : prepared.setup.q
    pv = isnothing(prepared) ? nothing : prepared.setup.pore_volume
    setup = setup_from_state(model, workspace.simulator.storage.state, workspace.parameters,
        pressure_forces; flux, pore_volumes = pv, evaluated = true,
        include_sources = isnothing(well_rates))
    if !isnothing(well_rates)
        wells = Dict{Symbol, Vector{Int}}()
        rates = Dict{Symbol, Vector{Float64}}()
        for (name, completions) in well_rates
            wells[name] = Int[cell for (cell, _) in completions]
            rates[name] = Float64[rate for (_, rate) in completions]
        end
        setup = FlowDiagnosticsSetup(model, setup.N, setup.q, setup.pore_volume,
            wells, setup.well_directions, setup.source_rates; perforation_rates = rates)
    end
    if isnothing(prepared)
        prepared = prepare_flow_diagnostics(setup; solver = workspace.solver)
        workspace.diagnostics = prepared
    else
        update_flow_diagnostics!(prepared, setup)
    end
    diagnostics = solve_flow_diagnostics!(prepared; kwargs...)
    return (setup = setup, diagnostics = diagnostics, pressure_state = pressure_state)
end
