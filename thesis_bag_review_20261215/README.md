# Thesis data review • 15 December 2026

**Use these bags for controller tracking and recovery figures.** The clearest three-controller comparison is the six reverse-only runs. For forward and mixed-direction tests, report recovery and interruption alongside tracking error. The same nominal goal often led to different paths.

## Scope and evidence

I read all 1,297,512 messages across the 24 experiment MCAPs and the separate mapping MCAP in `KINGSTON/rosbags/All_tests`. Every per-topic count matched its metadata. I decoded the plotting signals and checked their timestamps, numerical values, reference pairs, diagnostic records, planner events and interruption logs. Matching counts establish readability, but sensors can still miss updates before recording.

- [Plot review](plot_review.pdf) has a run index, four pages of paths and a page of traces for each experiment.
- [Run audit](run_audit.csv) lists bag-relative time windows, plan sequences, settings, sampling rates, gaps and timing statistics. The plan strings use F for forward and R for reverse. A slash separates planner solutions. A planned segment may never have been executed.
- [Older recordings](older_bags_metadata.csv) inventories the 20 other bags by metadata only. Nine list thesis diagnostics. Keep those sessions separate unless their operating conditions and configurations have been verified.

## Which runs to use

| Test | Reached on first published plan | Reached after replanning | Interrupted |
|---|---:|---:|---:|
| L_B_f | 4 | 2 | 0 |
| L_B_r | 6 | 0 | 0 |
| L_B_fr | 4 | 1 | 1 |
| L_R_fr | 1 | 4 | 1 |
| **Total** | **15** | **7** | **2** |

“Direct” means the planner reported arrival without a replan after the first fresh path. Earlier planning failures, brief stops and gear changes may still occur. “Recovered” means arrival after at least one replan. Of the 22 arrivals, 11 ended with controller status `complete` and 11 with `endpoint_deviation`. The controller specifies a 0.05 m endpoint tolerance and a 1 s measured-stop hold. Report the planner’s arrival and controller’s last status separately. The planner reported final axle distances of 0.03–0.19 m.

- **L_B_r** is the best first figure. All six ran one fresh reverse segment. Their goals match, but their paths and initial poses differ. The LQR articulation limit was 68.75° versus 80° for both MPC variants. The recorded overspeed tolerance was 0 for LQR and baseline MPC and 0.02 m/s for SWMPC.
- **L_B_f** has four forward-only arrivals. Both baseline MPC runs left the initial plan by about 0.5 m and used reverse during recovery. Compare the original forward legs separately and show the full recovery paths.
- **L_B_fr** has two direct LQR and two direct SWMPC arrivals. Baseline MPC run 1 lost CAN control at 46.7 s during the forward leg. Run 2 reached the goal after two replans, with 23 hitch intervals over 0.15 s between 49.54 and 60.84 s. The longest was 0.501 s. The controller logged 23 timeout cycles and one stale-hitch cycle.
- **L_R_fr** mixes FR and RFR solutions. Only LQR run 1 reached the goal on the first published plan. Baseline MPC run 1 lost hitch feedback after 158.60 s and the session reported a stale-feedback stop at 160.17 s. Run 2 completed after two replans with a 0.20 s hitch gap near 157 s.
- **Repeat priority** depends on the thesis claim. For two completed missions per condition, replace the two interrupted baseline MPC trials first. For identical-path comparisons, use matched references, starting poses and settings. Keep the original failures in the outcome counts. With two attempts per condition, present individual results and describe the trials as case studies.

## Signals and limits

| Figure | What is available |
|---|---|
| Truck and trailer paths | Paired map-frame truck trajectories and trailer paths. Truck pose from odometry at about 50 Hz and calibrated hitch feedback near 10 Hz support a trailer-axle estimate. There is no independent ground-truth pose stream. |
| Tracking and articulation | Spatial cross-track and wrapped heading errors, measured hitch angle, planned articulation, controller input and reference records. Use the calibrated trailer state for geometry. |
| Speed and steering | Published commands at about 19–20 Hz for LQR and baseline MPC and 10 Hz for SWMPC. Both vehicle reports are about 50 Hz. Use command and feedback timestamps separately. |
| Computation | Controller configuration, pipeline time, deadlines and status. Within the selected windows, baseline MPC missed 122 of 14,244 configured 50 ms deadlines. LQR missed 0 of 11,046 at 50 ms and SWMPC missed 0 of 6,919 at 100 ms. Pipeline time includes more than the solver. |
| Predictions and timing references | Every `/control/predicted_path` message contains zero poses. The planner’s `front_wheel_angle_rad` and `time_from_start` are zero throughout. Use spatial paths and the controller’s `debug.reference_row`, populated on all 30,506 tracking cycles. MPC-specific prediction data are in the nested debug records and need separate interpretation for each formulation. |
| Perception | Raw LiDAR is in the mapping bag only. The experiments have filtered obstacle clouds. The two forward LQR runs also lack `/hitch/selected_points`. Preserve the actual `lab_T_map_dec_15_tests` map files separately for map overlays. |

## How the previews were made

Windows start at the first trajectory stamped within the bag and end at the planner arrival, CAN disengagement or last diagnostic before a stale-feedback stop. This excludes previous latched references in L_B_f_MPC_2, L_B_r_LQR_2 and L_B_r_SWMPC_2, and post-run driving such as the long tail of L_B_fr_LQR_1. Planner event times use bag receipt time. Feedback and commands use message timestamps. Rates are sample counts divided by window length. Maximum gaps include window edges. All five core streams had finite plotted values and strictly increasing timestamps in these windows.

The plots interpolate truck position and unwrapped yaw to hitch timestamps. Trailer yaw is truck yaw minus the measured hitch angle. The axle lies 0.28 m behind the truck reference along truck heading, then 2.82 m behind the hitch along trailer heading, using the geometry recorded in all 24 bags. No hitch values are extrapolated after feedback loss. Breaks larger than 0.15 s are shown as gaps.

Cross-track error is the displacement from the closest point on the currently published trailer polyline projected onto the left normal of its interpolated heading. Heading error is estimated trailer yaw minus that heading, wrapped to ±180°. The planned hitch trace uses the paired truck and trailer headings. Six-point stop paths are omitted from reference and error traces. These are spatial comparisons and can differ from a controller’s internal reference. Full time traces include stops. For summary statistics, separate moving legs, stops and recovery, and report first-plan error before any reference change.
