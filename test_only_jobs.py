import csv, os, shutil, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wholerunner_baltimore'))
# resource_profiler stub beside import: use real one via temp copy dir
import importlib.util
spec = importlib.util.spec_from_file_location('wr', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wholerunner_baltimore', 'wholerunner.py'))
wr = importlib.util.module_from_spec(spec); spec.loader.exec_module(wr)

assert wr.parse_only_jobs('t1-proposed, t1-rt1') == ['t1-proposed','t1-rt1']
for bad in ('', 't1-ue,t1-ue'):
    try: wr.parse_only_jobs(bad); raise AssertionError(bad)
    except ValueError: pass
assert 't3-L600000-ue' in wr.expected_only_job_keys([1,3],[600000])
assert 't2-P' not in wr.expected_only_job_keys([1,2],[600000])

root = tempfile.mkdtemp()
def job(key, method, collect='scenario', test=1, level=600000):
    d = os.path.join(root,'test1',wr.METHOD_DIRS[method])
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d,'marker.txt'),'w').write(key)
    return {'key':key,'method':method,'collect':collect,'test':test,'level':level,'out_dir':d,'depends_on':None}
jobs = {'t1-proposed':job('t1-proposed','proposed','proposed'),
        't1-rt1':job('t1-rt1','realtime_1min'),
        't1-rt10':job('t1-rt10','realtime_10min'),
        't1-ue':job('t1-ue','ue')}
# summary: ue row (seed42), stale proposed row (seed42), proposed other seed, mpr row
with open(os.path.join(root,'summary.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=wr.SUMMARY_COLUMNS); w.writeheader()
    for seed,method,mpr in [(42,'ue',''),(42,'proposed',''),(43,'proposed',''),(42,'proposed','33')]:
        r={c:'' for c in wr.SUMMARY_COLUMNS}; r.update(seed=seed,test=1,level=600000,method=method,mpr=mpr,status='ok'); w.writerow(r)
open(os.path.join(root,'manifest.txt'),'w').write('validation manifest')

wr.apply_only_jobs(jobs, set(), ['t1-proposed','t1-rt1','t1-rt10'])
assert sorted(jobs)==['t1-proposed','t1-rt1','t1-rt10']
wr.scoped_clear_results(root, jobs, 42)
assert open(os.path.join(root,'test1','ue','marker.txt')).read()=='t1-ue', 'UE preserved'
for m in ('proposed','rt1','rt10'):
    assert os.path.isdir(os.path.join(root,'test1',m)) and not os.listdir(os.path.join(root,'test1',m)), m
rows=list(csv.DictReader(open(os.path.join(root,'summary.csv'))))
kept=[(r['seed'],r['method'],r['mpr']) for r in rows]
assert kept==[('42','ue',''),('43','proposed',''),('42','proposed','33')], kept
assert any(n.startswith('summary_pre_onlyjobs_') for n in os.listdir(root))
assert any(n.startswith('manifest_pre_onlyjobs_') for n in os.listdir(root))

# unknown / sweep rejected
try: wr.apply_only_jobs(dict(jobs), set(), ['t1-nope']); raise AssertionError
except ValueError: pass
sweep={'t2-P':{'collect':'sweep','depends_on':None}}
try: wr.apply_only_jobs(sweep, set(), ['t2-P']); raise AssertionError
except ValueError: pass

# bad summary header: nothing deleted
root2=tempfile.mkdtemp(); os.makedirs(os.path.join(root2,'test1','proposed'))
open(os.path.join(root2,'test1','proposed','marker.txt'),'w').write('x')
open(os.path.join(root2,'summary.csv'),'w').write('bogus,header\n1,2\n')
bad={'t1-proposed':{'method':'proposed','test':1,'level':600000,'out_dir':os.path.join(root2,'test1','proposed')}}
try: wr.scoped_clear_results(root2,bad,42); raise AssertionError
except SystemExit: pass
assert os.path.isfile(os.path.join(root2,'test1','proposed','marker.txt'))

# path escape refused
esc={'t1-ue':{'method':'ue','test':1,'level':600000,'out_dir':root}}
try: wr.scoped_clear_results(root,esc,42); raise AssertionError
except SystemExit: pass
assert open(os.path.join(root,'test1','ue','marker.txt')).read()=='t1-ue'
print('ALL ONLY-JOBS TESTS PASSED')
