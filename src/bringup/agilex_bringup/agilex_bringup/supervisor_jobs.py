"""Background work, task cancellation, recording flush and process shutdown."""
from pathlib import Path
import threading
import time

from .session import map_names, mapping_bags
from .supervisor_state import FOREIGN_NODES, GRAPH_SETTLE_S


class SessionJobs:
    def __init__(self, node):
        self.node = node

    def check_idle(self, robot=False):
        node = self.node
        if node.session.processes:
            raise RuntimeError("Stop the session first")
        if robot and node.config.mode != "robot":
            raise RuntimeError("Choose Robot first")

    def wait_for_others(self):
        """Raise if another session runs. Nodes this manager just stopped can linger in the graph a while."""
        node = self.node
        deadline = time.monotonic() + GRAPH_SETTLE_S
        while conflicts := FOREIGN_NODES & set(node.get_node_names()):
            if time.monotonic() > deadline:
                raise RuntimeError("Stop the other session first: " + ", ".join(sorted(conflicts)))
            time.sleep(0.5)

    def stop_sensor_recording(self):
        """Flush the bag, then stop the sensors."""
        node = self.node
        path = node.session.recording_path

        def stop():
            node.session.stop()
            node._refresh_files()
            if not (path / "metadata.yaml").exists():
                raise RuntimeError(f"Stopped; no bag was saved ({node.session.recording_problem()})")
        return node._work(stop, f"Saved {node._short(path)}. Press Make map to make a map from it.",
                          stopping=True)

    def saving(self):
        node = self.node
        return node._saver is not None and node._saver.is_alive()

    def task_running(self):
        node = self.node
        return node._tasker is not None and node._tasker.is_alive()

    def start_task(self, task, message, done=lambda: None, before=lambda: None):
        """Run a sensor check or map creation in the background; its summary becomes the message."""
        node = self.node
        node.task = task
        node.session.log_dir = task.log_dir

        def run():
            try:
                before()
                node.message = task.run()
            except Exception as error:
                node.message = str(error)
                if task is node.check:
                    node.check = None  # no results to show
            done()
        node._tasker = threading.Thread(target=run)
        node._tasker.start()
        node.message = message
        return message

    def refresh_files(self):
        node = self.node
        node.maps, node.bags = map_names(node.root), mapping_bags(node.root)
        node._files_s = time.monotonic()

    def short(self, path):
        node = self.node
        path = Path(path)
        return str(path.relative_to(node.root)) if path.is_relative_to(node.root) else str(path)

    def work(self, action, success, stopping=False):
        node = self.node
        node.busy, node.stopping = True, stopping
        if stopping:
            node.inhibit_pub.publish(node._Bool(data=True))
            node.manual_inhibit_pub.publish(node._Bool(data=True))
        node.message = "Stopping…" if stopping else "Starting…"

        def run():
            try:
                action()
                node.message = success
            except Exception as error:
                node.message = str(error)
            finally:
                node.busy = node.stopping = False
        node._worker = threading.Thread(target=run)
        node._worker.start()
        return node.message

    def shutdown(self):
        """Finish any step in progress, then stop everything this manager started."""
        node = self.node
        node.inhibit_pub.publish(node._Bool(data=True))
        node.manual_inhibit_pub.publish(node._Bool(data=True))
        if node._task_running():
            node.task.stop()
        for thread in (node._worker, node._saver, node._tasker):
            if thread is not None:
                thread.join()
        if node.session.processes or node.session.recorder:
            node.message = "Stopping…"
            node.busy = node.stopping = True
            node.stop_command()
            node.session.stop()
            node.stop_command()
