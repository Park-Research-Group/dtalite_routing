import csv, os
nodes={'125522','117445','107546','100574','89905','110626','131407','128973','97518','124291','122973','2619'}
for p in ('baltimore_files/network/input_node.csv','baltimore_files/network/input_link.csv'):
    print('\n',p, os.path.exists(p))
    if not os.path.exists(p): continue
    r=csv.DictReader(open(p)); print(r.fieldnames); n=0
    for row in r:
        vals={k.strip().lower():(v or '').strip() for k,v in row.items() if k}
        if 'node' in p and vals.get('node_id') in nodes: print(vals); n+=1
        if 'link' in p and (vals.get('from_node_id') in nodes or vals.get('to_node_id') in nodes):
            if vals.get('from_node_id') in nodes: print(vals); n+=1
    print('printed',n)
# demand shares for zones 165 327
import glob
for p in glob.glob('baltimore_files/demand/*.csv'):
    r=csv.DictReader(open(p)); fn=[c.strip().lower() for c in (r.fieldnames or [])]
    if not any('zone' in c for c in fn): continue
    rows=list(r); print('\n',p,len(rows),r.fieldnames)
    for row in rows[:2]: print(row)
