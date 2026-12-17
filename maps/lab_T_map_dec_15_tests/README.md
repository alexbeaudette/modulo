# December 15 Hunter parking tests

This working copy of `generated/lab_T_map_dec_15` uses the original localization
cloud and coordinates. The white boundary follows the T and encloses 99.33 m²
on the 10 cm occupancy grid. The corner beside the back of Bottom is bevelled
over 20 cm of each edge to stay inside the measured free floor. Check the
boundary against the lab before driving.

## Choose a parking goal

1. Select **Robot**, enable **Trailer**, choose **lab_T_map_dec_15_tests** and
   **Trailer parking (C++ V5)**, then press **Start**. Check the pose and scan
   alignment while **Observing**. The map origin was recorded without a trailer.
2. While stopped, clear any old goal with **Clear map** before engaging.
   Engaging can replay a retained goal. Clearing leaves the three taped spots
   intact and does not stop active motion.
3. Under **Pose and goal**, choose **Left**, **Right** or **Bottom** in **Spot…**.
   Choose **Forward in** for truck first or **Reverse in** for trailer first.
   The coordinates show the selected trailer axle goal. Selecting a direction
   alone never sends a goal.
4. When ready, **Engage** and press **Send goal** beside the spot. Check the
   direction on each trip. V5 can change gears during the approach. Other
   empty boxes may be used to turn, so keep them clear.

## Map and measurements

Each red box measures 4.71 m × 0.94 m. This gives a straight 4.51 m × 0.74 m
rig 10 cm on each side and at both ends when centred. These are painted-line
dimensions. Localization, tracking and planner tolerances affect final clearance.

Keep `parking_spots.json` with `lanelet2_map.osm`. The JSON stores the original
stationary measurements in metres and radians, including the truck pose and
hitch angle. All three trailer headings point out of the boxes. **Reverse in**
uses that exact trailer axle pose. **Forward in** rotates it 180° around the box
centre, shifting the axle by 3.59 m. V5 aims for an aligned rig.

The named OSM ways are Left (101), Right (102) and Bottom (103).
`entry_yaw_rad` gives the travel direction into each box. V5 compares this with
the requested heading to select the final gear. `parking_type=test` allows
manoeuvres across other empty markings. Boxes marked occupied remain obstacles.
