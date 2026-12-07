import json, pathlib, collections, math
import rosbag2_py
import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
ROOT=pathlib.Path.cwd(); OUT=ROOT/'.cache/thesis-review-20261112'; OUT.mkdir(parents=True,exist_ok=True)
TOPICS={'/control/thesis/diagnostic_data','/control/thesis/configuration','/control/command/control_cmd','/localization/kinematic_state','/vehicle/trailer_state','/vehicle/status/velocity_status','/planning/planner/trajectory','/planning/planner/trailer_path','/rosout','/safety/collision_stop/map','/safety/collision_stop/lidar','/agilex/session/status'}
def yaw(q): return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
def wrap(x): return (x+np.pi)%(2*np.pi)-np.pi
runs=[]; raw=[]
for bag in sorted((ROOT/'rosbags').glob('thesis*')):
 reader=rosbag2_py.SequentialReader(); reader.open(rosbag2_py.StorageOptions(uri=str(bag),storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
 types={t.name:get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in TOPICS}; data=collections.defaultdict(list)
 while reader.has_next():
  topic,payload,stamp=reader.read_next()
  if topic in types:
   msg=deserialize_message(payload,types[topic]); data[topic].append((stamp/1e9,msg))
 ds=[(t,json.loads(m.data)) for t,m in data['/control/thesis/diagnostic_data']]; config=json.loads(data['/control/thesis/configuration'][0][1].data)
 active=[(t,d) for t,d in ds if d['controller_pipeline_ms'] is not None]
 good=[(t,d) for t,d in active if d['debug'] and d['status'] in ('tracking','presteer')]
 trajectory=data['/planning/planner/trajectory'][-1][1]; path=data['/planning/planner/trailer_path'][-1][1]
 direction=int(np.sign(next(p.longitudinal_velocity_mps for p in trajectory.points if abs(p.longitudinal_velocity_mps)>0.001)))
 references=[(t,np.array([[p.pose.position.x,p.pose.position.y,yaw(p.pose.orientation)] for p in m.poses])) for t,m in data['/planning/planner/trailer_path']]
 ref=references[-1][1]; all_ref=np.concatenate([r for _,r in references]); reference_times=[t for t,_ in references]
 start=data['/planning/planner/trajectory'][0][0]; end=ds[-1][0]
 hitch=data['/vehicle/trailer_state']; hi=0; samples=[]
 for t,m in data['/localization/kinematic_state']:
  if not start<=t<=end: continue
  while hi+1<len(hitch) and hitch[hi+1][0]<=t: hi+=1
  gamma=hitch[hi][1].hitch_angle; psi=yaw(m.pose.pose.orientation); psi2=wrap(psi-gamma)
  point=np.array([m.pose.pose.position.x-0.28*np.cos(psi)-2.75*np.cos(psi2),m.pose.pose.position.y-0.28*np.sin(psi)-2.75*np.sin(psi2)])
  current_ref=references[max(0,np.searchsorted(reference_times,t,side='right')-1)][1]
  a,b=current_ref[:-1,:2],current_ref[1:,:2]; ab=b-a; u=np.clip(np.sum((point-a)*ab,axis=1)/np.maximum(np.sum(ab*ab,axis=1),1e-18),0,1)
  projected=a+u[:,None]*ab; idx=np.argmin(np.sum((point-projected)**2,axis=1)); angle=current_ref[idx,2]+u[idx]*wrap(current_ref[idx+1,2]-current_ref[idx,2]); xy=point-projected[idx]
  samples.append([t-start,*point,(-np.sin(angle)*xy[0]+np.cos(angle)*xy[1]),wrap(psi2-angle),gamma,m.twist.twist.linear.x])
 samples=np.array(samples); commands=np.array([[t-start,m.longitudinal.velocity,m.lateral.steering_tire_angle] for t,m in data['/control/command/control_cmd'] if start<=t<=end])
 speeds=[abs(d['debug']['raw_speed']) for _,d in good]; ms=[d['controller_pipeline_ms'] for _,d in active]; solve_ms=[d['controller_pipeline_ms'] for _,d in good]; safety={topic:sum(bool(m.data) for t,m in data[topic] if start<=t<=end) for topic in ['/safety/collision_stop/map','/safety/collision_stop/lidar']}
 summary={'bag':bag.name,'controller':config['controller'],'mode': sorted(set(m.mode for _,m in data['/agilex/session/status'])),'direction':direction,'gear_sequence':[int(np.sign(next(p.longitudinal_velocity_mps for p in m.points if abs(p.longitudinal_velocity_mps)>0.001))) for _,m in data['/planning/planner/trajectory']],'active_s':end-start,'diagnostics':len(ds),'calculations':len(active),'timeout_count':sum(bool(d['stop_reason'] and 'TimeoutError' in d['stop_reason']) for _,d in active),'pipeline_ms_median_p95_max':np.percentile(ms,[50,95,100]).tolist(),'tracking_pipeline_ms_median':float(np.median(solve_ms)),'deadline_misses':sum(d['deadline_missed'] for _,d in active),'statuses':dict(collections.Counter(d['status'] for _,d in ds)),'stop_reasons':dict(collections.Counter(d['stop_reason'] or 'none' for _,d in ds)),'solver_statuses':dict(collections.Counter(d['debug'].get('shared_core',{}).get('solver_status','') for _,d in good)),'safety_true_messages':safety,'command_abs_max_mps':float(np.max(abs(commands[:,1]))),'command_nonzero_fraction':float(np.mean(abs(commands[:,1])>1e-4)),'measured_abs_max_mps':float(np.max(abs(samples[:,-1]))),'trailer_distance_m':float(np.linalg.norm(np.diff(samples[:,1:3],axis=0),axis=1).sum()),'planned_trailer_length_m':float(sum(np.linalg.norm(np.diff(r[:,:2],axis=0),axis=1).sum() for _,r in references)),'cross_track_rmse_m':float(np.sqrt(np.mean(samples[:,3]**2))),'cross_track_abs_max_m':float(np.max(abs(samples[:,3]))),'heading_rmse_deg':float(np.rad2deg(np.sqrt(np.mean(samples[:,4]**2)))),'endpoint_trailer_error_m':float(np.linalg.norm(samples[-1,1:3]-ref[-1,:2])),'last_status':ds[-1][1]['status'],'gamma_abs_max_deg':float(np.rad2deg(np.max(abs(samples[:,5]))))}
 runs.append(summary); raw.append((summary,all_ref,samples,commands,active,start)); print(json.dumps(summary))
 logs=[{'t':t-start,'name':m.name,'level':m.level,'message':m.msg} for t,m in data['/rosout'] if m.level>=30 and start<=t<=end]
 (OUT/(bag.name+'_warnings.json')).write_text(json.dumps(logs,indent=2))
 if 'baseline' in bag.name:
  snapshots=[]
  for t,d in good:
   oi=max(0,np.searchsorted([x[0] for x in data['/localization/kinematic_state']],t-d['controller_pipeline_ms']/1000)-1)
   om=data['/localization/kinematic_state'][oi][1]; ht=max(0,np.searchsorted([x[0] for x in hitch],t-d['controller_pipeline_ms']/1000)-1); psi=yaw(om.pose.pose.orientation)
   snapshots.append({'state':[om.pose.pose.position.x,om.pose.pose.position.y,psi,wrap(psi-hitch[ht][1].hitch_angle),om.twist.twist.linear.x],'debug':d['debug']})
  (OUT/(bag.name+'_snapshots.json')).write_text(json.dumps(snapshots))
(OUT/'summary.json').write_text(json.dumps(runs,indent=2))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,4,figsize=(17,11))
order=['thesis_two_input_lqr','thesis_lqr_forward','thesis_statewise_MPC','thesis_stagewise_forward','thesis_baseline_mpc','thesis_baseline_forward']
for i,name in enumerate(order):
 summary,ref,samples,commands,active,start=next(r for r in raw if r[0]['bag']==name); row=i//2; col=2*(i%2)
 ax=axes[row,col]; ax.plot(ref[:,0],ref[:,1],'--',color='0.5',label='Planned trailer'); ax.plot(samples[:,1],samples[:,2],label='Measured trailer'); ax.scatter(*samples[0,1:3],marker='o',s=20); ax.set_aspect('equal',adjustable='datalim'); ax.set_title(f"{summary['controller']} / {'forward' if summary['direction']>0 else 'reverse'}"); ax.set_xlabel('Map x (m)'); ax.set_ylabel('Map y (m)'); ax.legend(fontsize=8); ax.grid(alpha=.25)
 ax=axes[row,col+1]; ax.plot(commands[:,0],commands[:,1],label='Command m/s'); ax.plot(samples[:,0],samples[:,-1],label='Measured m/s',alpha=.7); ax.set_xlabel('Seconds after reference'); ax.set_ylabel('Speed (m/s)'); ax.set_ylim(-.36,.36); ax.grid(alpha=.25); ax.legend(loc='upper left',fontsize=8)
 other=ax.twinx(); other.plot([t-start for t,d in active],[d['controller_pipeline_ms'] for t,d in active],color='tab:red',alpha=.45,lw=.7,label='Pipeline ms'); other.axhline(50,color='tab:red',ls=':',alpha=.7); other.set_ylim(0,300); other.set_ylabel('Pipeline (ms)',color='tab:red')
fig.suptitle('November 12 controller recordings: trailer paths, speed, and computation time',fontsize=15); fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=150); print('PLOT',OUT/'comparison.png')
