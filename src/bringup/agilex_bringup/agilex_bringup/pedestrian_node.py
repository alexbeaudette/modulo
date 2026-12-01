"""Live truck/trailer pedestrian supervisor; does not publish actuator commands."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

from .pedestrian_runtime import ArticulatedBody, PedestrianConfig, PedestrianRuntime, RoutePoint, TruckBody
from .pedestrian_source import HttpPedestrianSource, PedestrianDecoder, endpoint_url, estimate_person_bounds


def load_runtime_config(path, *, map_id, map_file):
    """Bind explicit experiment settings to exact map and verified alignment."""
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or data.get('schema') != 'agilex.pedestrian_runtime.v1'
            or data.get('map_id') != map_id):
        raise ValueError('pedestrian configuration does not match the selected map')
    digest = hashlib.sha256(Path(map_file).read_bytes()).hexdigest()
    if data.get('map_sha256') != digest:
        raise ValueError('pedestrian configuration map hash does not match lanelet2_map.osm')
    alignment = Path(data['alignment_path'])
    if not alignment.is_absolute():
        alignment = path.parent/alignment
    alignment_data = json.loads(alignment.read_text(encoding='utf-8'))
    if alignment_data.get('physical_validation') != 'verified':
        raise ValueError('pedestrian alignment requires physical_validation=verified after lab checks')
    if data.get('alignment_sha256') != hashlib.sha256(alignment.read_bytes()).hexdigest():
        raise ValueError('pedestrian alignment hash mismatch')
    endpoint_url(data['source_url'])
    PedestrianDecoder(alignment, map_id)
    policy = PedestrianConfig(**data['policy'])
    if policy.position_uncertainty_m < alignment_data.get('max_error_m', math.inf):
        raise ValueError('position uncertainty must include the alignment maximum error')
    cloud = data['cloud']
    expected = {'association_radius_m', 'padding_m', 'minimum_points', 'min_z_m', 'max_z_m', 'max_age_s'}
    if set(cloud) != expected:
        raise ValueError('cloud settings must explicitly specify '+', '.join(sorted(expected)))
    # Validate size settings before any motion process is started.
    estimate_person_bounds((0., 0.), (), fallback_radius_m=policy.fallback_radius_m,
                           **{k: v for k, v in cloud.items() if k != 'max_age_s'})
    if (type(cloud['max_age_s']) not in (float, int) or not math.isfinite(cloud['max_age_s'])
            or cloud['max_age_s'] <= 0):
        raise ValueError('cloud max_age_s must be positive and finite')
    data['alignment_path'] = str(alignment.resolve())
    return data, policy


def create_node_class():
    """Import ROS only at the adapter boundary, allowing offline policy checks."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from nav_msgs.msg import Odometry, Path as RosPath
    from agilex_msgs.msg import Trajectory as AgilexTrajectory, TrailerState
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Float64MultiArray, String
    from std_srvs.srv import Trigger
    from geometry_msgs.msg import PoseStamped
    from truck_hybrid_astar.msg import Trajectory
    from tf2_ros import Buffer, TransformListener

    class PedestrianNode(Node):
        def __init__(self):
            super().__init__('pedestrian_supervisor')
            for name, default in {'configuration_file': '', 'map_id': '', 'map_file': '',
                                  'truck_length': 1.10, 'truck_width': .74,
                                  'truck_rear_overhang': .15, 'trailer': False,
                                  'hitch_offset': .28, 'trailer_wheelbase': 2.75,
                                  'trailer_width': .62, 'trailer_front_overhang': .395,
                                  'trailer_rear_overhang': .51,
                                  'reference_format': 'hybrid_astar'}.items():
                self.declare_parameter(name, default)
            p = lambda name: self.get_parameter(name).value
            self.settings, policy = load_runtime_config(p('configuration_file'), map_id=p('map_id'),
                                                        map_file=p('map_file'))
            self.trailer = bool(p('trailer'))
            self.reference_format = p('reference_format')
            body = TruckBody(p('truck_length'), p('truck_width'), p('truck_rear_overhang'))
            if self.trailer:
                body = ArticulatedBody(body, TruckBody(p('trailer_wheelbase')+p('trailer_front_overhang')
                    +p('trailer_rear_overhang'), p('trailer_width'), p('trailer_rear_overhang')),
                    p('hitch_offset'), p('trailer_wheelbase'))
            self.runtime = PedestrianRuntime(policy, body)
            self.pending_route = self.pending_trailer = None
            self.hitch = None
            self.hitch_at = -math.inf
            self.source = HttpPedestrianSource(self.settings['source_url'], self.settings['alignment_path'],
                                               p('map_id'))
            self.odom = None
            self.odom_at = -math.inf
            self.cloud = ()
            self.cloud_at = -math.inf
            self.cloud_stamp_s = -math.inf
            self.cloud_reason = 'no_onboard_cloud_using_fallback'
            self.latest_boxes = ()
            self.enabled = True
            self.inhibit = True
            self.inhibit_at = -math.inf
            self.last_report = None
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            from rclpy.duration import Duration
            heartbeat_qos = QoSProfile(depth=1, lifespan=Duration(seconds=.3))
            self.decision_pub = self.create_publisher(String, '/safety/pedestrian/decision', heartbeat_qos)
            self.planner_pub = self.create_publisher(Float64MultiArray, '/safety/pedestrian/planner', heartbeat_qos)
            self.observation_pub = self.create_publisher(String, '/safety/pedestrian/observations', 1)
            self.configuration_pub = self.create_publisher(String, '/safety/pedestrian/configuration',
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(Odometry, '/localization/kinematic_state', self.on_odom,
                                     qos_profile_sensor_data)
            if self.reference_format == 'hybrid_astar':
                self.create_subscription(Trajectory, '/planning/hybrid_astar/trajectory', self.on_route, latched)
            else:
                self.create_subscription(AgilexTrajectory, '/planning/planner/trajectory', self.on_route, latched)
            if self.trailer:
                self.create_subscription(RosPath, '/planning/planner/trailer_path', self.on_trailer_path, latched)
                self.create_subscription(TrailerState, '/vehicle/trailer_state', self.on_hitch, 1)
            self.create_subscription(PoseStamped, '/planning/mission_planning/goal', self.on_goal, 1)
            self.create_subscription(PointCloud2, '/perception/obstacle_points', self.on_cloud,
                                     qos_profile_sensor_data)
            self.create_subscription(String, '/safety/pedestrian/planner_status', self.on_result, 1)
            # This is observation only: session remains the sole inhibit owner.
            from std_msgs.msg import Bool
            self.create_subscription(Bool, '/vehicle/auto_inhibit', self.on_inhibit, latched)
            self.create_service(Trigger, '/safety/pedestrian/release', self.release)
            self.create_service(Trigger, '/safety/pedestrian/reset_source', self.reset_source)
            self.configuration_pub.publish(String(data=json.dumps({
                'schema': 'agilex.pedestrian_configuration.v1', 'settings': self.settings,
                'body': asdict(self.runtime.body), 'qualified_clear': False,
                'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in ('pedestrian_node.py', 'pedestrian_runtime.py',
                                               'pedestrian_source.py', 'yield_supervisor.py')},
                'configuration_sha256': hashlib.sha256(Path(p('configuration_file')).read_bytes()).hexdigest(),
            }, allow_nan=False)))
            self.source.start()
            self.create_timer(.05, self.tick)

        def on_inhibit(self, msg):
            self.inhibit, self.inhibit_at = msg.data, time.monotonic()
            if msg.data:
                self.runtime.invalidate()

        def on_goal(self, msg):
            self.runtime.new_goal()
            self.runtime.set_route(())
            self.pending_route = self.pending_trailer = None

        def on_hitch(self, msg):
            angle = float(msg.hitch_angle)
            age = self.get_clock().now().nanoseconds*1e-9-(msg.stamp.sec+msg.stamp.nanosec*1e-9)
            if not math.isfinite(angle) or abs(angle) > math.radians(80) or not 0 <= age <= .5:
                self.hitch_at = -math.inf
                self.runtime.invalidate()
                return
            self.hitch, self.hitch_at = angle, time.monotonic()

        def on_trailer_path(self, msg):
            self.pending_trailer = msg
            self.commit_route()

        def on_odom(self, msg):
            now = time.monotonic()
            pose = msg.pose.pose
            q = pose.orientation
            values = (pose.position.x, pose.position.y,
                      math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
                      msg.twist.twist.linear.x)
            age = self.get_clock().now().nanoseconds*1e-9 - (msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9)
            if (msg.header.frame_id != 'map' or msg.child_frame_id != 'base_link'
                    or not all(math.isfinite(v) for v in (*values, q.x, q.y, q.z, q.w))
                    or abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1.) > .02
                    or not 0 <= age <= .5):
                self.odom_at = -math.inf
                self.runtime.invalidate()
                return
            if self.odom is not None and math.hypot(values[0]-self.odom[0], values[1]-self.odom[1]) > 1.:
                self.runtime.invalidate()
            self.odom, self.odom_at = values, now

        def on_route(self, msg):
            self.pending_route = msg
            self.commit_route()

        def commit_route(self):
            try:
                msg = self.pending_route
                if msg is None:
                    return
                if msg.header.frame_id != 'map':
                    raise ValueError('route frame must be map')
                if self.reference_format == 'hybrid_astar':
                    route = tuple(RoutePoint(p.x, p.y, p.yaw, p.velocity, int(p.direction)) for p in msg.points)
                else:
                    def yaw(q):
                        if not all(math.isfinite(v) for v in (q.x, q.y, q.z, q.w)) or abs(
                                q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1) > .02:
                            raise ValueError('invalid reference quaternion')
                        return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
                    trailer = self.pending_trailer
                    if self.trailer and (trailer is None or trailer.header != msg.header
                                         or len(trailer.poses) != len(msg.points)):
                        # Revoke route permission during an incomplete pair;
                        # never combine an old trailer leg with a new truck leg.
                        self.runtime.set_route(())
                        return
                    signs = [1 if p.longitudinal_velocity_mps > 0 else -1
                             for p in msg.points if p.longitudinal_velocity_mps != 0]
                    if not signs or len(set(signs)) != 1:
                        raise ValueError('expected one signed gear segment')
                    route = tuple(RoutePoint(p.pose.position.x, p.pose.position.y, yaw(p.pose.orientation),
                        p.longitudinal_velocity_mps, signs[0],
                        yaw(trailer.poses[i].pose.orientation) if self.trailer else None)
                        for i, p in enumerate(msg.points))
                    if self.trailer:
                        for point, sample in zip(route, trailer.poses):
                            x, y, _ = self.runtime.body.trailer_pose(point.pose, point.trailer_yaw)
                            if math.hypot(x-sample.pose.position.x, y-sample.pose.position.y) > .05:
                                raise ValueError('paired path disagrees with Hunter rearward hitch geometry')
                self.runtime.set_route(route)
            except (ValueError, TypeError, OverflowError):
                self.runtime.set_route(())

        def on_result(self, msg):
            try:
                result = json.loads(msg.data)
                if (result['schema'] != 'agilex.pedestrian_planner.v1'
                        or type(result['generation']) is not int or result['generation'] < 0
                        or result['state'] not in ('accepted', 'failed')):
                    raise ValueError('invalid planner result')
                self.runtime.planner_result(result['generation'], result['state'])
            except (ValueError, KeyError, TypeError):
                self.runtime.invalidate()

        def on_cloud(self, msg):
            # Exact acquisition-time TF; latest-pose transforms would misregister
            # clouds on a moving robot and are deliberately not substituted.
            try:
                from sensor_msgs_py.point_cloud2 import read_points
                stamp = rclpy.time.Time.from_msg(msg.header.stamp)
                age = (self.get_clock().now()-stamp).nanoseconds*1e-9
                if not 0 <= age <= self.settings['cloud']['max_age_s'] or not msg.header.frame_id:
                    raise ValueError('stale or unframed onboard cloud')
                transform = self.tf.lookup_transform('map', msg.header.frame_id, stamp).transform
                q, t = transform.rotation, transform.translation
                # Full quaternion rotation preserves height gates with non-planar mounting.
                rotation = ((1-2*(q.y*q.y+q.z*q.z), 2*(q.x*q.y-q.z*q.w), 2*(q.x*q.z+q.y*q.w)),
                            (2*(q.x*q.y+q.z*q.w), 1-2*(q.x*q.x+q.z*q.z), 2*(q.y*q.z-q.x*q.w)),
                            (2*(q.x*q.z-q.y*q.w), 2*(q.y*q.z+q.x*q.w), 1-2*(q.x*q.x+q.y*q.y)))
                points = []
                for point in read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True):
                    xyz = tuple(float(v) for v in point)
                    points.append(tuple(sum(row[j]*xyz[j] for j in range(3))+offset
                                        for row, offset in zip(rotation, (t.x, t.y, t.z))))
                self.cloud, self.cloud_at = tuple(points), time.monotonic()
                self.cloud_stamp_s = stamp.nanoseconds*1e-9
                self.cloud_reason = 'fresh_stamped_onboard_extent'
            except Exception as error:
                self.cloud, self.cloud_at = (), -math.inf
                self.cloud_reason = 'fallback_extent:'+str(error)

        def current(self, now):
            snapshot = self.source.snapshot(now)
            cloud_settings = self.settings['cloud']
            cloud_age = self.get_clock().now().nanoseconds*1e-9-self.cloud_stamp_s
            cloud = self.cloud if (now-self.cloud_at <= cloud_settings['max_age_s']
                                  and 0 <= cloud_age <= cloud_settings['max_age_s']) else ()
            if not cloud:
                self.cloud_reason = 'no_fresh_onboard_cloud_using_fallback'
            c = self.runtime.config
            boxes = tuple(estimate_person_bounds(xy, cloud, fallback_radius_m=c.fallback_radius_m,
                **{k: v for k, v in cloud_settings.items() if k != 'max_age_s'}).expanded(
                    c.position_uncertainty_m+c.person_speed_bound_mps*c.acquisition_age_bound_s)
                for xy in snapshot.xy)
            self.latest_boxes = boxes
            fresh = snapshot.fresh and 0 <= now-self.odom_at <= .5
            if self.trailer:
                fresh = fresh and 0 <= now-self.hitch_at <= .5
            return snapshot, fresh, boxes

        def release(self, request, response):
            now = time.monotonic()
            _, fresh, boxes = self.current(now)
            if self.inhibit or now-self.inhibit_at > .3:
                response.success, response.message = False, 'Engage the supervised session first'
                return response
            if self.odom is None:
                response.success, response.message = False, 'fresh measured odometry is required'
                return response
            response.success, response.message = self.runtime.release(fresh=fresh,
                measured_speed=self.odom[3], current_boxes=boxes)
            return response

        def reset_source(self, request, response):
            self.runtime.invalidate()
            self.source.reset()
            response.success, response.message = True, 'source continuity reset; wait for fresh data, then confirm route clearance'
            return response

        def tick(self):
            now = time.monotonic()
            try:
                snapshot, fresh, boxes = self.current(now)
                pose = self.odom[:3] if self.odom else (0., 0., 0.)
                if self.trailer:
                    pose = (*pose, pose[2]-(self.hitch or 0.))
                speed = self.odom[3] if self.odom else 0.
                # A terminal-only launch has no session inhibit publisher. In that
                # mode command ownership still remains in MPC/CAN; execution
                # permission requires the normal session owner.
                enabled = not self.inhibit and now-self.inhibit_at <= .3
                report, overlay = self.runtime.step(now, pose, speed, fresh=fresh, boxes=boxes, enabled=enabled)
                if not fresh:
                    overlay = [0.]  # immediate planner invalidation; never plan stale observations
                report.update(source_reason=snapshot.reason, alignment_sha256=snapshot.alignment_sha256,
                              cloud_reason=self.cloud_reason, map_id=snapshot.map_id, trailer=self.trailer)
                self.observation_pub.publish(String(data=json.dumps(dict(
                    schema='agilex.pedestrian_observations.v1', source_session=snapshot.session_id,
                    sequence=snapshot.sequence, source_stamp_s=snapshot.source_stamp_s,
                    acquisition_age_s=None, qualified_clear=False, fresh=snapshot.fresh,
                    map_xy=snapshot.xy,
                    alignment_sha256=snapshot.alignment_sha256, cloud_stamp_s=(
                        self.cloud_stamp_s if math.isfinite(self.cloud_stamp_s) else None),
                    boxes=[asdict(b) for b in boxes]), allow_nan=False)))
            except Exception as error:
                self.runtime.invalidate()
                report = dict(schema='agilex.pedestrian_decision.v1', state='HOLD', speed_limit_mps=0.,
                              stop_requested=True, reason='supervisor_error:'+str(error), enabled=True,
                              source_fresh=False, operator_release_required=False)
                # Do not replace the live layer with an empty one on failure.
                # Invalidating its heartbeat immediately retains the planner hold.
                overlay = [0.]
            self.last_report = report
            self.decision_pub.publish(String(data=json.dumps(report, allow_nan=False)))
            if overlay is not None:
                self.planner_pub.publish(Float64MultiArray(data=overlay))

    return PedestrianNode


def main(args=None):
    import rclpy

    rclpy.init(args=args)
    node = None
    try:
        node = create_node_class()()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.source.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
