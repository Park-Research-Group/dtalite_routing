import csv, collections
csv.field_size_limit(10000000)
p='results_cal_new/test1/ue/full_results/output_agent.csv'
r=csv.DictReader(open(p)); cols={c.strip().lower():c for c in r.fieldnames if c}
def g(row,k): return row[cols[k]].strip() if k in cols else ''
inc=[]; tot=collections.Counter(); bad=collections.Counter()
oz=collections.Counter(); dz=collections.Counter(); on=collections.Counter(); dn=collections.Counter(); firstlink=collections.Counter()
for row in r:
    aid=int(float(g(row,'agent_id'))); band='warmup' if aid>=70000000 else 'internal'
    tot[band]+=1
    if g(row,'complete_flag').lower() in ('c','complete','completed','1','true','yes'): continue
    bad[band]+=1; oz[g(row,'from_zone_id')]+=1; dz[g(row,'to_zone_id')]+=1
    on[g(row,'from_origin_node_id')]+=1; dn[g(row,'to_destination_node_id')]+=1
    nodes=g(row,'path_node_sequence').replace(';',' ').split()
    if len(nodes)>=2: firstlink[(nodes[0],nodes[1])]+=1
print('totals',tot,'incomplete',bad)
for name,c in [('origin zones',oz),('dest zones',dz),('origin nodes',on),('dest nodes',dn),('first links',firstlink)]:
    print('\nTop',name); [print(k,v) for k,v in c.most_common(15)]
# worst links by tt/ff with volume
p2='results_cal_new/test1/ue/full_results/output_LinkMOE.csv'
r=csv.DictReader(open(p2)); cols={c.strip().lower():c for c in r.fieldnames if c}; rows=[]
for row in r:
    try:
        tt=float(row[cols['travel_time']]); ff=float(row[cols['free-flow_travel_time']]); v=float(row[cols['total_link_volume']]); cap=float(row[cols['link_capacity_in_vhc_per_hour']])
    except: continue
    if ff>0 and v>100: rows.append((tt/ff,tt,ff,v,cap,row[cols.get('from_node_id','')],row[cols.get('to_node_id','')],row[cols.get('name','')] if 'name' in cols else ''))
print('\nWorst links tt/ff (vol>100): ratio tt ff vol cap from to name')
for x in sorted(rows,reverse=True)[:25]: print('%.1f %.1f %.2f %.0f %.0f %s %s %s'%x)
