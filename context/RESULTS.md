# Results

Measured on one CPU core. Times are the solve alone; `first` includes compiling.
"Largest difference" is the worst saved value of the example, judged against the
largest value of its own track (`~/scratch/diag/excompare.py`), not the column from
`measure.py --compare`.

## Step 5: compiled steps (checkout at the step-5 commits)

### A private vehicle model

Flight script to 35 s, five variants. Ratios are 5.0.1 time over this checkout's time.

| Variant | Repeat speedup | First solve (with compiling) | Worst track difference |
| --- | --- | --- | --- |
| a. as it is, 35 s | 27.9x | 1.2x faster | 2.1e-7 |
| b. 300 s, through shutdown and apogee | 58x | not yet measured | 5.2e-6 |
| c. steady wind, tilted rail | 28.2x | not yet measured | 3.0e-7 |
| d. `event=True` on both tank valves | 9.1x | not yet measured | 2.1e-7 |
| e. 10 Hz `sample_rate` on both tank valves | 9.3x | not yet measured | 4.8e-7 |

Variant b misses 1e-6 in one track, an angular acceleration, after about 280 s.
5.0.1 against itself, with one initial attitude value changed by 4e-16, differs by
5.6e-6 in the same track. The difference is round-off growing through the flight,
not an error of the new engine, and no change that is not bit-identical can meet
1e-6 there.

Where the repeat of variant a still goes (profiled): rate probes and initialization
about 45%, steps at events about 20%, consistency at events about 20%, and the
compiled steps themselves about 4%.
Each Python step that remains costs about 20 ms, mostly loading guards, storing
values and snapshots.

### Examples

| Model | Solve | 5.0.1 first / repeat (s) | Now first / repeat (s) | Speedup first / repeat | Largest difference |
| --- | --- | --- | --- | --- | --- |
| arrays/1draining_tank | Transient | 0.0895 / 0.0548 | 1.7537 / 0.0310 | 0.1x / 1.8x | 3.02e-16 |
| arrays/2thermal_cells | Transient | 0.0584 / 0.0447 | 2.1962 / 0.0302 | 0.0x / 1.5x | 2.83e-12 |
| arrays/3vector_math | Transient | 0.0130 / 0.0066 | 0.0913 / 0.0073 | 0.1x / 0.9x | 0.00e+00 |
| general/2balance_basic | SteadyState | 0.0043 / 0.0013 | 0.0039 / 0.0014 | 1.1x / 0.9x | 0.00e+00 |
| general/3balance_multiple | SteadyState | 0.0075 / 0.0033 | 0.0053 / 0.0022 | 1.4x / 1.5x | 0.00e+00 |
| general/4composition_mixer | SteadyState | 0.0075 / 0.0031 | 0.0059 / 0.0021 | 1.3x / 1.5x | 0.00e+00 |
| general/5composition_splitter | SteadyState | 0.0053 / 0.0021 | 0.0079 / 0.0022 | 0.7x / 1.0x | 0.00e+00 |
| general/8map_manual | SteadyState | 0.0060 / 0.0020 | 0.0055 / 0.0018 | 1.1x / 1.1x | 0.00e+00 |
| linearization/1steady_state | SteadyState | 0.0268 / - | 0.0287 / - | 0.9x / - | 0.00e+00 |
| linearization/2transient | SteadyState | 0.0121 / - | 0.0126 / - | 1.0x / - | 3.76e-07 |
| linearization/2transient | Transient | 0.0508 / - | 0.4485 / - | 0.1x / - |  |
| linearization/3steady_state_sweep | SteadyState | 0.1025 / - | 1.8183 / - | 0.1x / - | 2.38e-08 |
| steady_state/0function_lookup | SteadyState | 0.0171 / 0.0127 | 0.0214 / 0.0174 | 0.8x / 0.7x | 0.00e+00 |
| steady_state/1simple_pipe | SteadyState | 0.0084 / 0.0048 | 0.0087 / 0.0048 | 1.0x / 1.0x | 0.00e+00 |
| steady_state/2compressible_flow | SteadyState | 0.8573 / 0.7433 | 0.7331 / 0.6862 | 1.2x / 1.1x | 0.00e+00 |
| steady_state/3custom_component | SteadyState | 0.0287 / 0.0223 | 0.0264 / 0.0217 | 1.1x / 1.0x | 0.00e+00 |
| steady_state/4cavitating_venturi | SteadyState | 0.0925 / 0.0876 | 0.1049 / 0.1005 | 0.9x / 0.9x | 0.00e+00 |
| steady_state/5heat_exchanger | SteadyState | 0.1471 / 0.1755 | 0.1094 / 0.1305 | 1.3x / 1.3x | 0.00e+00 |
| steady_state/6flow_splitter | SteadyState | 0.0455 / 0.0271 | 0.0347 / 0.0286 | 1.3x / 0.9x | 0.00e+00 |
| steady_state/7flow_mixer | SteadyState | 0.0084 / 0.0049 | 0.0089 / 0.0049 | 1.0x / 1.0x | 0.00e+00 |
| steady_state/8turbopump | SteadyState | 0.0086 / 0.0048 | 0.0086 / 0.0046 | 1.0x / 1.0x | 0.00e+00 |
| steady_state/9equilibrium_nozzle | SteadyState | 0.0856 / 0.0721 | 0.0559 / 0.0532 | 1.5x / 1.4x | 0.00e+00 |
| testing/1test_data_anchoring | Transient | 0.9356 / 0.8954 | 1.0363 / 0.6547 | 0.9x / 1.4x | 1.92e-03 |
| testing/2sensor_events | Transient | 0.1768 / 0.1382 | 0.1370 / 0.1221 | 1.3x / 1.1x | 0.00e+00 |
| testing/3sequences_and_commands | Transient | 0.3759 / 0.2313 | 0.8134 / 0.1922 | 0.5x / 1.2x | 5.24e-11 |
| transient/10custom_component | Transient | 0.1782 / 0.1715 | 1.9988 / 0.2148 | 0.1x / 0.8x | 1.41e-03 |
| transient/12heat_transfer | Transient | 1.1043 / 1.0020 | 1.3791 / 1.2042 | 0.8x / 0.8x | 5.27e-07 |
| transient/13heat_exchanger | SteadyState | 0.2189 / 0.2317 | 0.3480 / 0.2766 | 0.6x / 0.8x | 8.84e-08 |
| transient/13heat_exchanger | Transient | 0.6225 / 0.6422 | 2.0998 / 1.3855 | 0.3x / 0.5x |  |
| transient/14force_steady_heat_transfer | SteadyState | 0.0226 / 0.0181 | 0.0265 / 0.0214 | 0.9x / 0.8x | 1.00e+00 |
| transient/14force_steady_heat_transfer | Transient | 0.1973 / 0.1965 | 0.5231 / 0.3258 | 0.4x / 0.6x |  |
| transient/14force_steady_heat_transfer | SteadyState | 0.0192 / 0.0213 | 0.0206 / 0.0195 | 0.9x / 1.1x |  |
| transient/14force_steady_heat_transfer | SteadyState | 0.2756 / 0.2355 | 0.2872 / 0.2951 | 1.0x / 0.8x |  |
| transient/15force_steady_fluid | SteadyState | 0.0445 / 0.0358 | 0.0429 / 0.0373 | 1.0x / 1.0x | 4.14e-04 |
| transient/15force_steady_fluid | Transient | 0.2234 / 0.2270 | 2.3582 / 0.1997 | 0.1x / 1.1x |  |
| transient/15force_steady_fluid | SteadyState | 0.0354 / 0.0390 | 0.0369 / 0.0376 | 1.0x / 1.0x |  |
| transient/15force_steady_fluid | SteadyState | 0.4085 / 0.3604 | 2.4424 / 2.7265 | 0.2x / 0.1x |  |
| transient/16piston_cylinder | Transient | 1.8394 / 1.6830 | 2.0794 / 1.7150 | 0.9x / 1.0x | 6.88e-11 |
| transient/17balloon | Transient | 0.5734 / 0.5327 | 2.5172 / 0.5688 | 0.2x / 0.9x | 2.83e-09 |
| transient/18relief_valve | Transient | 1.8202 / 1.8843 | 3.8639 / 2.0100 | 0.5x / 0.9x | 1.09e-08 |
| transient/19combustion_nozzle | SteadyState | 1.6993 / 2.1474 | 1.7571 / 1.8972 | 1.0x / 1.1x | 1.53e-07 |
| transient/19combustion_nozzle | Transient | 70.6192 / 70.5254 | 65.0532 / 66.4663 | 1.1x / 1.1x |  |
| transient/1simple_pipe | Transient | 0.5052 / 0.3866 | 0.6179 / 0.4781 | 0.8x / 0.8x | 1.09e-11 |
| transient/20cavitating_venturi | SteadyState | 0.1682 / 0.1544 | 0.1879 / 0.1789 | 0.9x / 0.9x | 5.37e-07 |
| transient/20cavitating_venturi | Transient | 7.5918 / 8.8410 | 10.4433 / 9.3494 | 0.7x / 0.9x |  |
| transient/21gas_turbine | Transient | 3.0451 / 2.4565 | 4.0073 / 1.6575 | 0.8x / 1.5x | 7.55e-12 |
| transient/22heatsink_tca | Transient | 2.4327 / 2.1620 | 3.8706 / 3.3076 | 0.6x / 0.7x | 4.30e-07 |
| transient/23water_hammer | SteadyState | 0.1415 / 0.0793 | 0.1781 / 0.0975 | 0.8x / 0.8x | 8.15e-03 |
| transient/23water_hammer | Transient | 0.7932 / 0.9396 | 1.6309 / 1.0779 | 0.5x / 0.9x |  |
| transient/24closed_loop_control | Transient | 0.2244 / 0.2096 | 1.8813 / 0.1663 | 0.1x / 1.3x | 9.23e-07 |
| transient/25sudden_valve_opening | Transient | 1.1387 / 2.8471 | 2.2652 / 2.9411 | 0.5x / 1.0x | 2.84e+00 |
| transient/26engine_startup | SteadyState | 0.1039 / 0.1011 | 0.1029 / 0.0935 | 1.0x / 1.1x | 1.52e+00 |
| transient/26engine_startup | Transient | 11.2622 / - | 13.0758 / - | 0.9x / - |  |
| transient/27pid_throttle | SteadyState | 0.0895 / 0.0857 | 0.1204 / 0.0885 | 0.7x / 1.0x | 8.48e-07 |
| transient/27pid_throttle | Transient | 5.4229 / 5.8105 | 7.4678 / 7.2771 | 0.7x / 0.8x |  |
| transient/28reaction_control | Transient | 0.3733 / 0.3920 | 2.9315 / 0.4534 | 0.1x / 0.9x | 1.84e-10 |
| transient/29thrust_vectoring_lqr | Transient | 0.0909 / 0.0700 | 0.4835 / 0.0826 | 0.2x / 0.8x | 2.37e-16 |
| transient/2node_inertia | SteadyState | 0.0417 / 0.0356 | 0.0478 / 0.0402 | 0.9x / 0.9x | 6.42e-05 |
| transient/2node_inertia | Transient | 1.6008 / 1.5376 | 2.3820 / 1.8521 | 0.7x / 0.8x |  |
| transient/31cruise_control | Transient | 1.6788 / 1.6590 | 4.6223 / 1.8772 | 0.4x / 0.9x | 3.32e-06 |
| transient/32stock_market | Transient | 4.4426 / - | 6.5265 / - | 0.7x / - | 7.36e-08 |
| transient/33predator_prey | Transient | 3.3842 / 3.3068 | 5.7045 / 3.5322 | 0.6x / 0.9x | 2.31e-10 |
| transient/33predator_prey | Transient | 2.4599 / 2.2717 | 4.8057 / 2.8836 | 0.5x / 0.8x |  |
| transient/3shock_tube | Transient | 0.3380 / 0.3423 | 2.1539 / 1.6177 | 0.2x / 0.2x | 5.95e-14 |
| transient/4copv_blowdown | Transient | 5.3591 / 5.8167 | 6.5520 / 5.9522 | 0.8x / 1.0x | 1.26e-06 |
| transient/5component_coupling | Transient | 0.0544 / 0.0429 | 2.0625 / 0.0292 | 0.0x / 1.5x | 4.05e-14 |
| transient/6bang_bang_control | Transient | 15.0935 / - | 16.2067 / - | 0.9x / - | 1.48e-05 |
| transient/7pump_transient | SteadyState | 0.0452 / 0.0385 | 0.0586 / 0.0513 | 0.8x / 0.8x | 1.00e+00 |
| transient/7pump_transient | Transient | 0.7751 / 0.6506 | 3.6385 / 1.1607 | 0.2x / 0.6x |  |
| transient/8flow_mixer | SteadyState | 0.0509 / 0.0337 | 0.0379 / 0.0298 | 1.3x / 1.1x | 1.37e-06 |
| transient/8flow_mixer | Transient | 11.7589 / 12.4546 | 12.5337 / 12.8817 | 0.9x / 1.0x |  |
| transient/9flow_splitter | SteadyState | 0.0784 / 0.0925 | 0.1017 / 0.0823 | 0.8x / 1.1x | 1.85e+00 |
| transient/9flow_splitter | Transient | 6.7521 / 6.2184 | 7.4156 / 6.5309 | 0.9x / 1.0x |  |
| benchmarks/vehicle | Transient | 7.4985 / 7.2856 | 2.7396 / 0.1317 | 2.7x / 55.3x | 1.21e-07 |

Notes:

- Most transient examples are near 1x because they keep `history="full"`, and the
  compiled step loop does not run with full history yet. That is the next step.
- First solves are slower because compiling costs 0.5 to 3 s per model. A disk
  cache and compiling only where it pays are planned (DESIGN step 8).
- Differences over 1e-6 are in balance errors and in derivatives that are near zero
  (`mass_dot` of a node at rest, `*_error`). With compiling off, every example is
  bit-identical to 5.0.1. The differences come from exact compiled Jacobians, which
  change where Newton stops inside the tolerance. 5.0.1's own round-off floor for
  the same examples is being measured.
- `25sudden_valve_opening`, `26engine_startup`, `6bang_bang_control` and
  `32stock_market` fail their repeat solve in 5.0.1 too (a bug in RISKS.md).
