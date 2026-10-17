# One sample of the truck reference. The tracked point is the rear-axle centre (base_link).
float64 x                 # [m] in Trajectory.header.frame_id
float64 y                 # [m]
float64 yaw               # [rad] truck heading
float64 curvature         # [1/m] dyaw / d(signed distance) = tan(steering) / wheelbase
float64 steering          # [rad] front tire angle, positive left (feed-forward / pre-steer target)
float64 velocity          # [m/s] signed, negative = reverse; 0 at each cusp and at the end
float64 s                 # [m] distance travelled from the first point of the whole plan
float64 time_from_start   # [s] from the first point of the whole plan
int8 direction            # +1 forward, -1 reverse (also defined where velocity is 0)
