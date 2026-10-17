# Truck-only reference from hybrid_astar_truck_planner.
# publish_mode "segment": one gear segment per message (no cusp inside it); the
# next one follows once the truck has stopped at the end of this one.
# publish_mode "full": the whole plan, cusps marked by velocity 0 and a direction change.
# An empty points array means "no plan: stop".
std_msgs/Header header
uint32 segment_index      # gear segment held by this message (0 in full mode)
uint32 segment_count      # gear segments in the whole plan
TrajectoryPoint[] points
