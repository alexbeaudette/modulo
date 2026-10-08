# Python Controller Conventions

- Controller logic lives in `src/four_state_mpc/`.
- Examples live in `examples/`.
- Tests live in `tests/`.
- Validation-only path generation lives in `validation/`.
- Keep plotting and animation outside `src/four_state_mpc/`.
- Preserve the MATLAB prototype behavior first; improve behavior only after a
  separate explicit decision.
- Expose solver status through controller debug output.
