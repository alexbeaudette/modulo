import sys,pathlib,importlib.util,time,json,numpy as np
ROOT=pathlib.Path.cwd()
for name in ['truck_lqr','truck_trailer_lqr','thesis_controllers']: sys.path.insert(0,str(ROOT/'src/control'/name))
from thesis_controllers.backend import ThesisBackend
from thesis_controllers.execution import path_reference
from thesis_controllers.core.mpc import _reference_builder_base as ref_module, error_state_v1_mpc as controller_module
from truck_trailer_lqr.reference import paired_rows
from truck_lqr.reference import split_path
from truck_lqr.core import Limits
import rosbag2_py
from rosidl_runtime_py.utilities import get_message
from rclpy.serialization import deserialize_message
import math
OUT=ROOT/'.cache/thesis-review-20261112'
def yaw(q): return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
def load_old(name,file):
 spec=importlib.util.spec_from_file_location('thesis_controllers.core.mpc.'+name,file); module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module); return module
old_projection=load_old('_old_segment','/tmp/original_thesis_segment_manager.py').closest_point_on_segment
old_prediction=load_old('_old_qp','/tmp/original_thesis_qp_solver.py').build_prediction_matrices
new_projection=ref_module.closest_point_on_segment; new_prediction=controller_module.build_prediction_matrices
results=[]
for bag in ['thesis_baseline_mpc','thesis_baseline_forward']:
 reader=rosbag2_py.SequentialReader();reader.open(rosbag2_py.StorageOptions(uri=str(ROOT/'rosbags'/bag),storage_id='mcap'),rosbag2_py.ConverterOptions('','')); types={t.name:get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in ['/planning/planner/trajectory','/planning/planner/trailer_path']}; messages={}
 while reader.has_next():
  topic,payload,t=reader.read_next()
  if topic in types: messages[topic]=deserialize_message(payload,types[topic])
 snapshots=json.loads((OUT/(bag+'_snapshots.json')).read_text()); outputs=[]; timings=[]; problems=[]
 for version,projection,prediction in [('before',old_projection,old_prediction),('after',new_projection,new_prediction)]:
  ref_module.closest_point_on_segment=projection; controller_module.build_prediction_matrices=prediction
  b=ThesisBackend('thesis_baseline_mpc',Limits(max_steering_rate=np.deg2rad(20),gain_floor=.1),directory=ROOT/'src/control/thesis_controllers/config')
  rows=paired_rows(messages['/planning/planner/trajectory'],messages['/planning/planner/trailer_path'],b,yaw);segment=split_path(rows,b)[0];path=path_reference(segment)
  solver=b.controller.solver; captured=[]
  class Capture:
   def solve(self,p): captured.append(p); return solver.solve(p)
  b.controller.solver=Capture();values=[];elapsed=[]
  for snapshot in snapshots:
   row=segment.sample(snapshot['debug']['station_m']); row[6]=snapshot['debug']['shared_core']['V1_reference']; state=np.array(snapshot['state']); direction=snapshot['debug']['direction'];previous=[direction*.02,direction*.025]
   begin=time.perf_counter();out=b.evaluate(state,row,previous,path=path);elapsed.append((time.perf_counter()-begin)*1000);values.append([out.delta,out.speed])
  outputs.append(np.array(values)); timings.append(elapsed);problems.append(captured)
 for before,after in zip(*problems):
  for key in ['H','f','Ax','Bu','D','lower','upper']:
   np.testing.assert_array_equal(getattr(before,key),getattr(after,key))
 np.testing.assert_array_equal(*outputs)
 record={'bag':bag,'samples':len(snapshots),'before_ms_median_p95_max':np.percentile(timings[0],[50,95,100]).tolist(),'after_ms_median_p95_max':np.percentile(timings[1],[50,95,100]).tolist(),'commands_and_qp_identical':True}
 results.append(record);print(json.dumps(record),flush=True)
(OUT/'optimization_verification.json').write_text(json.dumps(results,indent=2))
