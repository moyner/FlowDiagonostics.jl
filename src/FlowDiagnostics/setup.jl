"""
    setup_flow_diagnostics(result, model, forces; step_index=lastindex(result.states), parameters=setup_parameters(model))
    setup_flow_diagnostics(result, case::JutulCase; step_index=lastindex(result.states))

Extract a reservoir-volume flux snapshot and well topology for a saved state.
Scheduled forces are indexed by report step, including when ministeps are saved.
"""
function setup_flow_diagnostics(result::ReservoirSimResult, model, forces;
        step_index::Int = lastindex(result.states), parameters = setup_parameters(model))
    checkbounds(result.states, step_index)
    states, _, reports = Jutul.expand_to_ministeps(result.result)
    return setup_from_state(model, states[step_index], parameters,
        forces_at_step(forces, reports[step_index]))
end

function setup_flow_diagnostics(result::ReservoirSimResult, case::JutulCase;
        step_index::Int = lastindex(result.states))
    return setup_flow_diagnostics(result, case.model, case.forces;
        step_index, parameters = case.parameters)
end

forces_at_step(forces::AbstractVector, step_index) = forces[step_index]
forces_at_step(forces, step_index) = forces

function setup_from_state(model, state, parameters, forces; flux = nothing,
        pore_volumes = nothing, evaluated = false, include_sources = true)
    reservoir = reservoir_model(model)
    reservoir_state = model isa MultiModel ? state[:Reservoir] : state
    reservoir_parameters = get(parameters, :Reservoir, parameters)
    full_state = evaluated ? Jutul.as_value(reservoir_state) :
        evaluate_state(reservoir, reservoir_state, reservoir_parameters)
    neighbors = reservoir.domain.representation.neighborship
    flux = isnothing(flux) ? zeros(size(neighbors, 2)) : flux
    compute_total_flux!(flux, reservoir, full_state, neighbors)
    pv = full_state.FluidVolume
    pv = isnothing(pore_volumes) ? collect(Float64, pv) : copyto!(pore_volumes, pv)
    wells = collect_well_cells(model)
    directions = Dict{Symbol, Symbol}()
    for name in keys(wells)
        direction = control_direction(get_well_control(forces, name))
        direction != :disabled && (directions[name] = direction)
    end
    sources = collect_source_rates(forces, reservoir, full_state; include_sources)
    rates = collect_perforation_rates(model, state, parameters, forces, full_state, wells;
        evaluated)
    return FlowDiagnosticsSetup(model, neighbors, flux, pv, wells, directions, sources;
        perforation_rates = rates)
end

function evaluate_state(model, state, parameters)
    return Jutul.JutulStorage(Jutul.evaluate_all_secondary_variables(model, state, parameters))
end

function compute_total_flux!(flux, model, state, neighbors)
    eq = get(model.equations, :mass_conservation, nothing)
    if isnothing(eq)
        eq = model.equations[:pressure].conservation
    end
    return compute_total_flux!(flux, model, state, neighbors, eq.flow_discretization,
        Jutul.flux_type(eq))
end

function compute_total_flux!(flux, model, state, neighbors, disc, flux_type)
    for face in eachindex(flux)
        gradient, upstream = face_discretization(disc, neighbors, face)
        flux[face] = sum(darcy_phase_volume_fluxes(face, state, model,
            flux_type, gradient, upstream))
    end
    return flux
end

face_discretization(disc::Jutul.PotentialFlow, neighbors, face) =
    (disc.kgrad[face], disc.upwind[face])

function face_discretization(::Jutul.TwoPointPotentialFlowHardCoded, neighbors, face)
    left, right = neighbors[1, face], neighbors[2, face]
    return Jutul.TPFA(left, right, 1), Jutul.SPU(left, right)
end

function collect_well_cells(model)
    wells = Dict{Symbol, Vector{Int}}()
    if model isa MultiModel
        for (name, well_model) in pairs(model.models)
            model_or_domain_is_well(well_model) || continue
            geometry = physical_representation(well_model.data_domain)
            wells[name] = collect(Int, vec(geometry.perforations.reservoir))
        end
    end
    return wells
end

function collect_source_rates(forces, reservoir, state; include_sources = true)
    sources = Dict{Symbol, Pair{Int, Float64}}()
    reservoir_forces = get_reservoir_forces(forces)
    isnothing(reservoir_forces) && return sources
    terms = get(reservoir_forces, :sources, nothing)
    if include_sources && !isnothing(terms)
        for (index, source) in enumerate(terms)
            iszero(source.value) && continue
            rate = source_volume_rate(reservoir.system, state, source)
            iszero(rate) || (sources[Symbol(:Source_, index)] = Int(source.cell) => rate)
        end
    end
    boundaries = get(reservoir_forces, :bc, nothing)
    if !isnothing(boundaries)
        for (index, bc) in enumerate(boundaries)
            iszero(bc.trans_flow) && continue
            rate = boundary_volume_rate(reservoir, state, bc)
            iszero(rate) || (sources[Symbol(:Boundary_, index)] = Int(bc.cell) => rate)
        end
    end
    return sources
end

function source_volume_rate(system, state, source)
    if !(system isa Union{ImmiscibleSystem, SinglePhaseSystem})
        source.type == JutulDarcy.VolumeSource && return Float64(source.value)
        throw(ArgumentError("Use reservoir-volume sources with $(typeof(system))"))
    end
    cell = source.cell
    rho = state.PhaseMassDensities
    rho_ref = JutulDarcy.reference_densities(system)
    kr = haskey(state, :RelativePermeabilities) ? state.RelativePermeabilities : 1.0
    mu = state.PhaseViscosities
    return sum(eachphase(system)) do ph
        density = rho[ph, cell]
        args = (cell, source, rho_ref[ph], kr, mu, ph)
        if applicable(JutulDarcy.phase_source, args..., density)
            mass = JutulDarcy.phase_source(args..., density)
        else
            mass = JutulDarcy.phase_source(args...)
        end
        return mass / density
    end
end

function boundary_volume_rate(reservoir, state, bc)
    system = reservoir.system
    cell = bc.cell
    system isa Union{ImmiscibleSystem, SinglePhaseSystem} ||
        throw(ArgumentError("Flow boundary diagnostics require an immiscible or single-phase system"))
    phases = eachphase(system)
    mobility = sum(ph -> state.PhaseMobilities[ph, cell], phases)
    rate = bc.trans_flow * (bc.pressure - state.Pressure[cell]) * mobility
    rate <= 0 && return rate
    rho = state.PhaseMassDensities
    rho_in = bc.density
    if isnothing(rho_in)
        rho_in = sum(ph -> state.Saturations[ph, cell] * rho[ph, cell], phases)
    end
    if isnothing(bc.fractional_flow)
        total_mass = sum(ph -> state.TotalMasses[ph, cell], phases)
        specific_volume = sum(ph -> state.TotalMasses[ph, cell] / rho[ph, cell], phases) / total_mass
    else
        specific_volume = sum(ph -> bc.fractional_flow[ph] / rho[ph, cell], phases)
    end
    return rate * rho_in * specific_volume
end

function collect_perforation_rates(model, state, parameters, forces, reservoir_state, wells;
        evaluated = false)
    rates = Dict{Symbol, Vector{Float64}}()
    isempty(wells) && return rates
    system = reservoir_model(model).system
    for pair in model.cross_terms
        pair.target == :Reservoir && haskey(wells, pair.source) || continue
        ct = pair.cross_term
        pressure = ct isa JutulDarcy.Sequential.PressureReservoirFromWellFlowCT
        if pressure
            ct = ct.parent
        end
        ct isa JutulDarcy.ReservoirFromWellFlowCT || continue
        name = pair.source
        mask = well_mask(forces, name)
        if !(system isa Union{ImmiscibleSystem, SinglePhaseSystem})
            # Multicomponent cross terms return component mass rates.
            # The diagnostic solver can infer well volume from face fluxes.
            filter_open_completions!(wells[name], mask)
            continue
        end
        well = model[name]
        if evaluated
            well_state = Jutul.as_value(state[name])
        else
            well_parameters = haskey(parameters, name) ? parameters[name] : setup_parameters(well)
            well_state = evaluate_state(well, state[name], well_parameters)
        end
        rho_ref = JutulDarcy.reference_densities(system)
        mass = zeros(number_of_phases(system))
        rates[name] = map(eachindex(ct.reservoir_cells)) do i
            completion_is_open(mask, i) || return 0.0
            conn = JutulDarcy.cross_term_perforation_get_conn(ct, i, well_state, reservoir_state)
            perforation_flux! = !pressure && haskey(well_state, :MassFractions) ?
                JutulDarcy.simple_well_perforation_flux! : JutulDarcy.multisegment_well_perforation_flux!
            perforation_flux!(mass, system, reservoir_state, well_state, rho_ref, conn)
            multiplier = isnothing(mask) ? 1.0 : mask.values[i]
            return -multiplier * sum(ph -> mass[ph] /
                reservoir_state.PhaseMassDensities[ph, conn.reservoir], eachphase(system))
        end
    end
    return rates
end

function filter_open_completions!(cells, mask)
    if !isnothing(mask)
        deleteat!(cells, findall(iszero, mask.values))
    end
    return cells
end

control_direction(::InjectorControl) = :injector
control_direction(::ProducerControl) = :producer
control_direction(control) = :disabled

well_mask(::Nothing, name) = nothing
function well_mask(forces, name)
    well_forces = get(forces, name, nothing)
    return isnothing(well_forces) ? nothing : get(well_forces, :mask, nothing)
end

completion_is_open(mask, i) = isnothing(mask) || !iszero(mask.values[i])

function get_reservoir_forces(forces)
    if forces isa NamedTuple || forces isa AbstractDict
        if haskey(forces, :Reservoir)
            return forces[:Reservoir]
        elseif haskey(forces, :sources) || haskey(forces, :bc)
            return forces
        end
    end
    return nothing
end

function get_well_control(forces, name::Symbol)
    if !(forces isa NamedTuple || forces isa AbstractDict)
        return nothing
    end
    for key in (:Facility, Symbol(name, :_ctrl))
        controller = get(forces, key, nothing)
        isnothing(controller) && continue
        control = get(controller, :control, nothing)
        if !isnothing(control) && haskey(control, name)
            return control[name]
        end
    end
    return nothing
end
