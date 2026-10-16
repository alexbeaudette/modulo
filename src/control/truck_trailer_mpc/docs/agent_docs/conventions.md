# Python Controller Conventions

- Controller logic lives in `truck_trailer_mpc/core/`.
- Controller tests live in the workspace's top-level `tests/control/`.
- Keep standalone demos and offline experiments outside this runtime module.
- Keep plotting and animation outside `truck_trailer_mpc/core/`.
- Preserve the MATLAB prototype behavior first; improve behavior only after a
  separate explicit decision.
- Expose solver status through controller debug output.
