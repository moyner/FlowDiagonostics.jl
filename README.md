# FlowDiagnostics.jl

Compute cell-average forward and backward time of flight (TOF) and steady
tracers from JutulDarcy reservoir-volume fluxes.

```julia
using JutulDarcy, FlowDiagnostics

setup = setup_flow_diagnostics(result, case; step_index = 1)
diagnostics = solve_flow_diagnostics(setup;
    perforation_tracers = :INJ1, compute_well_tof = true)
residence_time = diagnostics.forward_tof .+ diagnostics.backward_tof

series = flow_diagnostics_all_states(case, result)

pressure = solve_pressure_flow_diagnostics(case)
velocity = pressure.setup.q
```

Saved ministeps use the forces for their report step. Flux extraction uses the
reservoir's spatial discretization and evaluated pore volumes. The pressure
entry point runs one sequential pressure step with frozen transport variables
for single-phase and immiscible models with simple wells. It also accepts
`(model, state0, forces; dt)` without a simulation case.

The upwind systems use completion volume rates and reservoir pore volume.
A source cell has a finite cell-average TOF, including the time spent in
the cell. Cells beyond the reach of a source use `max_tof`. Well tracers
are split by each completion's volumetric contribution. When multiple
completions share a cell, their tracers can be fractional even in that cell.
Completion keys are of the form `:INJ1_perf_1`. The option accepts `:all`,
one name, or a vector or tuple of names. With `compute_well_tof=true`, tracer
moments provide conditional TOFs in `forward_tof_by_well` and
`backward_tof_by_well`, including when `compute_tracers=false`. The saved-run
workflow infers completion volumes from cell flux balance for black-oil and
compositional well models.

## Repeated scenarios

For successive velocity snapshots on the same grid, call
`prepare_flow_diagnostics(setup)` once, then
`update_flow_diagnostics!(workspace, next_setup)` and
`solve_flow_diagnostics!(workspace)`. The direct solver reuses its sparse
matrix pattern, symbolic factorization, scratch arrays, and result buffers.
A numeric refactorization still runs when the flow field changes.
`solver=:reordered` rebuilds the flow ordering on each update.

For a static model without modeled wells, pass signed reservoir-volume
completion rates to the reusable pressure simulator.

```julia
workspace = prepare_pressure_flow_diagnostics(reservoir_case)
solve_pressure_flow_diagnostics!(workspace;
    well_rates = Dict(:I => [1 => 1e-3], :P => [10 => -1e-3]))
moved = solve_pressure_flow_diagnostics!(workspace;
    well_rates = Dict(:I => [2 => 1e-3], :P => [10 => -6e-4], :P2 => [9 => -4e-4]))
```

Positive rates inject and negative rates produce. `injection_fractions`
specifies the phase fractions for immiscible injection and defaults to the
first phase. Use `forces` to change targets, limits, or completion masks on
a fixed modeled-well topology. Changing a modeled well's coupling geometry
requires a new pressure workspace. A workspace belongs to one task. In-place
diagnostics and pressure fluxes share its buffers and are overwritten on the
next solve. Use `solve_flow_diagnostics(workspace)` to keep an independent
diagnostic snapshot.
