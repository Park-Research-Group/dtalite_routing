import csv, collections
for p,total in [('baltimore_files/demand/ei_ie_od_distribution.csv',141144),('baltimore_files/demand/warmup_ei_ie_od_distribution.csv',193681)]:
    rows=list(csv.DictReader(open(p))); print('\n',p,'rows',len(rows),'share sum',sum(float(r['share']) for r in rows))
    for key in ('from_zone_id','to_zone_id','from_node_id','to_node_id','direction'):
        c=collections.Counter()
        for r in rows: c[r[key]]+=float(r['share'])
        print(key, [(k,round(v*total),round(v*100,1)) for k,v in c.most_common(12)])
