"""Session-service dispatch and configuration, motion and mapping commands."""
from pathlib import Path
import threading

from .session import MapMaker, RuntimeSensorCheck
from .vehicle_profiles import load_profile


class SessionCommands:
    def __init__(self, node):
        self.node = node

    def on_command(self, request, response):
        node = self.node
        try:
            response.message = node.execute(request) or ""
            response.accepted = True
        except Exception as error:
            response.accepted, response.message = False, str(error)
            node.message = str(error)
        node.publish_status(force=True)
        return response

    def set_sim_speed(self, client, speed):
        node = self.node
        from rcl_interfaces.srv import SetParametersAtomically
        from rclpy.parameter import Parameter
        parameters = {"max_speed": float(speed)}
        if node.session.config.kinematics == "ackermann":
            parameters["max_reverse_speed"] = float(min(node.session.reverse_speed_limit, speed))
        request = SetParametersAtomically.Request(parameters=[
            Parameter(name, value=value).to_parameter_msg() for name, value in parameters.items()])
        future = client.call_async(request)
        finished = threading.Event()
        future.add_done_callback(lambda _: finished.set())
        if not finished.wait(5.):
            raise RuntimeError("Max speed update timed out; motion remains stopped")
        result = future.result().result
        if not result.successful:
            raise RuntimeError("Max speed update rejected: " + result.reason)

    def execute(self, request):
        node = self.node
        C = node.Command.Request
        if node.busy:
            raise RuntimeError("Busy; wait for the current step to finish")
        if node._task_running():
            checking = node.task is node.check
            if request.command != C.STOP:
                raise RuntimeError(("Checking the sensors" if checking else "Making a map") +
                                   "; wait for the result or press Stop")
            threading.Thread(target=node.task.stop).start()
            return "Stopping…"
        if request.command in (C.RECORD_SENSORS, C.MAKE_MAP):
            problem = node.config.runtime.mapping_problem
            if problem:
                raise RuntimeError(problem)
        handlers = {
            C.CONFIGURE: self.configure,
            C.SET_SIM_STEERING_DELAY: self.set_sim_steering_delay,
            C.SET_MAX_SPEED: self.set_max_speed,
            C.START: self.start,
            C.SAVE_SLAM_MAP: self.save_slam_map,
            C.CHECK_SENSORS: self.check_sensors,
            C.MAKE_MAP: self.make_map,
            C.RECORD_SENSORS: self.record_sensors,
            C.ENGAGE: self.engage,
            C.DISENGAGE: self.disengage,
            C.STOP: self.stop,
            C.RECORD: self.record,
            C.STOP_RECORDING: self.stop_recording,
        }
        handler = handlers.get(request.command)
        if handler is None:
            raise RuntimeError(f"Unknown command {request.command}")
        return handler(request)

    def configure(self, request):
        node = self.node
        active = bool(node.session.processes)
        if active:
            raise RuntimeError("Stop the session before changing the setup")
        profile_path = getattr(request, "vehicle_profile", "")
        if profile_path:
            load_profile(profile_path)
            profile_path = str(Path(profile_path).resolve())
        previous_profile = node.config.vehicle_profile
        node.config = node.config.updated(
            mode=request.mode, trailer=request.trailer, map_name=request.map, planner=request.planner,
            controller=request.controller, can_interface=request.can_interface, imu_port=request.imu_port,
            steer_delay_s=request.steer_delay_s, vehicle_profile=profile_path,
            max_speed_mps=getattr(request, "max_speed_mps", 0.) or None,
            operation=getattr(request, "operation", ""))
        if node.config.vehicle_profile != previous_profile:
            node._saved_goal, node._last_replayed_goal = None, None
            node._goal_pending = False
        node._refresh_files()
        node.message = node.config.runtime.problem or ("Ready to start." if node.config.operation in ("manual", "mapping") or node.config.map_name in node.maps else
            f"Map {node.config.map_name} not found under maps/.")
        return node.message

    def set_sim_steering_delay(self, request):
        node = self.node
        active = bool(node.session.processes)
        if node.config.mode != "simulation":
            raise RuntimeError("Steering delay is a simulation setting")
        updated = node.config.updated(steer_delay_s=request.steer_delay_s)
        if not active:
            node.config = updated
            node.message = f"Simulation steering delay: {updated.steer_delay_s:.2f} s"
            return node.message
        if node._sim_delay_pending:
            raise RuntimeError("Wait for the steering delay update to finish")
        if not node._sim_parameters.service_is_ready():
            raise RuntimeError("Simulator is not ready to change steering delay")
        from rcl_interfaces.srv import SetParametersAtomically
        from rclpy.parameter import Parameter
        parameters = SetParametersAtomically.Request(parameters=[
            Parameter("steer_delay_s", value=float(updated.steer_delay_s)).to_parameter_msg()])
        session_config = node.session.config
        node._sim_delay_pending = True

        def done(future):
            node._sim_delay_pending = False
            if node.session.config is not session_config or not node.session.processes:
                return
            try:
                result = future.result().result
                if not result.successful:
                    raise RuntimeError(result.reason)
                node.config = updated
                node.session.config = updated
                node.message = f"Simulation steering delay: {updated.steer_delay_s:.2f} s"
            except Exception as error:
                node.message = f"Steering delay update failed: {error}"
            node.publish_status(force=True)

        node._sim_parameters.call_async(parameters).add_done_callback(done)
        return "Updating simulation steering delay…"

    def set_max_speed(self, request):
        node = self.node
        active = bool(node.session.processes)
        if not node.config.vehicle_profile or node.config.operation != "autonomy":
            raise RuntimeError("Select an autonomous vehicle session to set max speed")
        updated = node.config.updated(max_speed_mps=request.max_speed_mps)
        if not active:
            node.config = updated
            node.message = f"Max speed: {updated.max_speed_mps:.2f} m/s"
            return node.message
        if node.session.sensor_recording or node._sim_delay_pending:
            raise RuntimeError("Finish the current recording or settings update first")
        if node.session.config.mode == "simulation":
            client = (node._differential_parameters if node.session.config.kinematics == "differential"
                      else node._sim_parameters)
            if not client.service_is_ready():
                raise RuntimeError("Simulator is not ready to change max speed")
        resume = node.session.motion

        def update_speed():
            if resume:
                node.session.stop_motion()
                node._wait_for_standstill()
            if node.session.config.mode == "simulation":
                node._set_sim_speed(client, updated.max_speed_mps)
            node.session.set_max_speed(updated.max_speed_mps)
            node.config = node.session.config
            if resume:
                node._engage()

        return node._work(update_speed, f"Max speed: {updated.max_speed_mps:.2f} m/s."
                          + (" Replanning saved goal…" if resume and node._saved_goal is not None else ""))

    def start(self, request):
        node = self.node
        node._check_idle()
        node.seen.clear()
        node._motion_feedback = None
        node._diagnostics.clear()
        node._manual_feedback_waiting = False
        node.check = None
        config = node.config
        return node._work(lambda: node._wait_for_others() or node.session.start(config),
                          "Manual driving: release both bumpers, then hold the manual enable bumper."
                          if config.operation == "manual" else
                          "2D mapping: release both bumpers, hold the manual enable bumper to drive. Save SLAM map before Stop."
                          if config.operation == "mapping" else "Observing: set the initial pose, then Engage.")

    def save_slam_map(self, request):
        node = self.node
        active = bool(node.session.processes)
        if not active or node.session.config.operation != "mapping":
            raise RuntimeError("Start a 2D mapping session first")
        from .session import artifact_name
        name = artifact_name(request.map)
        if not name:
            raise RuntimeError("Enter a new map name")
        client = node.create_client(node.Command, "/agilex/slam/save")

        def save_slam():
            try:
                if not client.wait_for_service(timeout_sec=3.):
                    raise RuntimeError("SLAM map saver is not ready; check the slam component log")
                future = client.call_async(node.Command.Request(map=name))
                finished = threading.Event()
                future.add_done_callback(lambda _: finished.set())
                if not finished.wait(15.):
                    raise RuntimeError("SLAM map save timed out; check maps/generated before retrying")
                result = future.result()
                if not result.accepted:
                    raise RuntimeError(result.message)
                node._refresh_files()
                node.config = node.config.updated(map_name=f"generated/{name}")
            finally:
                node.destroy_client(client)
        return node._work(save_slam, f"Saved maps/generated/{name}. Review the map before autonomous driving.")

    def check_sensors(self, request):
        node = self.node
        node._check_idle(robot=True)
        runtime = node.config.runtime
        runtime.require_supported()
        node.seen.clear()
        node._diagnostics.clear()
        node.check = RuntimeSensorCheck(node.root, node.config, node.fresh, detail=node.feedback_detail)
        return node._start_task(node.check, "Checking " + ", ".join(label for _, label in runtime.sensors) + "…",
                                before=node._wait_for_others)

    def make_map(self, request):
        node = self.node
        node._check_idle()
        node._refresh_files()
        if request.bag not in node.bags:
            raise RuntimeError(f"No recording {request.bag!r} with LiDAR under rosbags/")
        maker = MapMaker(node.root, request.bag, node.config.trailer, name=request.map)
        if (node.root / "maps" / maker.map_name).exists():
            raise RuntimeError(f"{maker.map_name} already exists; choose it under Map")

        def done():
            node._refresh_files()
            if maker.created:
                node.config = node.config.updated(map_name=maker.map_name)
        return node._start_task(maker, f"Making the map from {request.bag}; this takes a few minutes…", done)

    def record_sensors(self, request):
        node = self.node
        node._check_idle(robot=True)
        node.seen.clear()
        node.check = None
        config = node.config
        name = request.bag
        return node._work(lambda: node._wait_for_others() or node.session.record_sensors(config, name),
                          "Starting the sensors; recording begins once all three send data."
                          + (" Drive with the manual enable bumper after releasing both bumpers."
                             if config.kinematics == "differential" else ""))

    def engage(self, request):
        node = self.node
        active = bool(node.session.processes)
        if not active or node.session.motion or node.session.sensor_recording:
            raise RuntimeError("Start a session first")
        if node.session.config.operation in ("manual", "mapping"):
            raise RuntimeError("This is a manual session. Use the gamepad enable bumper to drive.")
        if not node.ready():
            raise RuntimeError("Waiting for feedback: " + ", ".join(node._missing()))
        return node._work(node._engage, "Engaged: replanning saved goal…" if node._saved_goal is not None
                          else "Engaged: send a goal.")

    def disengage(self, request):
        node = self.node
        if not node.session.motion:
            raise RuntimeError("Not engaged")
        return node._work(node.session.stop_motion, "Motion stopped; still observing.", stopping=True)

    def stop(self, request):
        node = self.node
        active = bool(node.session.processes)
        if not active:
            raise RuntimeError("No session is running")
        if node.session.sensor_recording:
            return node._stop_sensor_recording()
        return node._work(node.session.stop, "Stopped.", stopping=True)

    def record(self, request):
        node = self.node
        if node._saving():
            raise RuntimeError("Still saving the last recording")
        node.session.start_recording(request.bag)
        node.message = f"Recording to {node._short(node.session.recording_path)}"
        return node.message

    def stop_recording(self, request):
        node = self.node
        if node.session.recorder is None or node._saving():
            raise RuntimeError("Not recording")
        if node.session.sensor_recording:
            return node._stop_sensor_recording()
        path = node._short(node.session.recording_path)

        def save():
            node.session.stop_recording()
            node.message = f"Saved {path}"
        node._saver = threading.Thread(target=save)
        node._saver.start()
        node.message = f"Saving {path}…"
        return node.message
