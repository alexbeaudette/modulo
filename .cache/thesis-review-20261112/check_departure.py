exec(open('/tmp/verify_baseline_optimization.py').read().split('results=[]')[0])
sys.path.insert(0,str(ROOT/'src/sim/agilex_sim'))
from agilex_sim.model import TruckTrailerModel,ModelParams
from thesis_controllers.execution import ThesisFollower
summaries=[]
for bag in ['thesis_baseline_mpc','thesis_baseline_forward']:
 r=rosbag2_py.SequentialReader();r.open(rosbag2_py.StorageOptions(uri=str(ROOT/'rosbags'/bag),storage_id='mcap'),rosbag2_py.ConverterOptions('',''));types={t.name:get_message(t.type) for t in r.get_all_topics_and_types() if t.name in ['/planning/planner/trajectory','/planning/planner/trailer_path']};messages={}
 while r.has_next():
  topic,payload,t=r.read_next()
  if topic in types:messages[topic]=deserialize_message(payload,types[topic])
 b=ThesisBackend('thesis_baseline_mpc',Limits(max_steering_rate=np.deg2rad(20),gain_floor=.1),directory=ROOT/'src/control/thesis_controllers/config');rows=paired_rows(messages['/planning/planner/trajectory'],messages['/planning/planner/trailer_path'],b,yaw);f=ThesisFollower(b);f.set_path(rows)
 model=TruckTrailerModel(ModelParams());model.reset(*rows[0,:3]);model.state.gamma=rows[0,2]-rows[0,5];start=np.array(model.trailer_pose()[:2]); ms=[]; maximum=0.
 for k in range(200):
  s=model.state;state=[s.x,s.y,s.yaw,s.trailer_yaw,s.velocity];now=time.perf_counter();speed,steer=f.step(state,s.steer,now_s=k*.05);ms.append(1000*(time.perf_counter()-now));model.command(speed,steer);model.advance(.05);maximum=max(maximum,abs(speed))
 assert model.state.velocity*rows[0,8]>.1
 assert np.linalg.norm(np.array(model.trailer_pose()[:2])-start)>1.
 result={'bag':bag,'simulated_s':10.,'final_speed_mps':model.state.velocity,'max_command_mps':maximum,'trailer_displacement_m':float(np.linalg.norm(np.array(model.trailer_pose()[:2])-start)),'status':f.status,'pipeline_ms_median_p95_max':np.percentile(ms,[50,95,100]).tolist()};summaries.append(result);print(json.dumps(result),flush=True)
(OUT/'departure_verification.json').write_text(json.dumps(summaries,indent=2))
