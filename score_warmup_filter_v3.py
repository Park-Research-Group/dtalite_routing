import csv, sys
csv.field_size_limit(10000000)
links={}
for r in csv.DictReader(open('baltimore_files/network/input_link.csv')):
    k=(int(float(r['from_node_id'])),int(float(r['to_node_id'])))
    if k not in links:
        try: links[k]=float(r['free_flow_time'])
        except: pass
path='results_cal_new/test1/ue/full_results/output_agent.csv'
fh=open(path); r=csv.DictReader(fh); cols={c.strip().lower():c for c in r.fieldnames if c}
print('columns',r.fieldnames)
idc=cols.get('agent_id'); depc=cols.get('departure_time_in_min')
ttc=next((v for k,v in cols.items() if 'travel_time' in k and 'min' in k),None)
pc=next((v for k,v in cols.items() if k in ('path','route','node_sequence','path_node_sequence') or 'path' in k),None)
print('using',idc,depc,ttc,pc)
if not pc: sys.exit('No path column; paste columns')
agents=[]; unknown=0
for row in r:
    try: aid=int(float(row[idc]))
    except: continue
    if aid<70000000: continue
    dep=float(row[depc]); tt=float(row[ttc])
    nodes=[]
    for x in row[pc].replace(';',' ').replace(',',' ').split():
        try: nodes.append(int(float(x)))
        except: pass
    ff=0; ok=True
    for a,b in zip(nodes,nodes[1:]):
        if (a,b) not in links: ok=False; break
        ff+=links[(a,b)]
    if not ok or len(nodes)<2: unknown+=1; ff=9999
    cf=row[cols.get('complete_flag','')].strip() if 'complete_flag' in cols else '1'
    done=cf.lower() in ('c','complete','completed','1','true','yes')
    if not done: tt=9999
    agents.append((dep,tt,ff))
print('warmup',len(agents),'unknown route',unknown,'actual spill',sum(d+t>1020 for d,t,f in agents))
for buf in (0,5,10,15,20,30,45):
    kept=[a for a in agents if a[0]+a[2]+buf>1020]
    spill=[a for a in agents if a[0]+a[1]>1020]
    tp=sum(1 for d,t,f in kept if d+t>1020)
    print(f"buffer {buf:2d} kept {len(kept)} ({len(kept)/len(agents)*100:.1f}%) recall {tp/len(spill)*100:.1f}% precision {tp/len(kept)*100 if kept else 0:.1f}%")

print("\nWarmup vehicles actually in network (full-demand run):")
for T,label in ((1020,"5:00"),(1030,"5:10"),(1040,"5:20"),(1050,"5:30"),(1060,"5:40"),(1070,"5:50"),(1080,"6:00")):
    present=[a for a in agents if a[0]<=T<a[0]+a[1]]
    line=f"{label} pm: {len(present)} ({len(present)/len(agents)*100:.1f}% of all warmup, {len(present)/366585*100:.1f}% of 5:00 spill)"
    for buf in (5,10,15):
        kept=sum(1 for d,t,f in present if d+f+buf>1020)
        line+=f" | buf{buf} keeps {kept/len(present)*100:.1f}%" if present else ""
    print(line)
