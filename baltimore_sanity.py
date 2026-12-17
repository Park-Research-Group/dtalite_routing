import csv, collections, statistics, sys
links=list(csv.DictReader(open('baltimore_files/network/input_link.csv')))
print('link columns', list(links[0]))
moe_path='results_cal_new/test1/ue/predicted_LinkMOE.csv'
with open(moe_path) as fh:
    r=csv.DictReader(fh); print('moe columns', r.fieldnames); rows=list(r)
def get(r,*names):
    for n in names:
        if n in r and r[n] not in ('',None): return r[n]
    return None
def f(v):
    try: return float(v)
    except: return 0.0
vol={}
for r in rows:
    u=int(f(get(r,'from_node_id','from_node','u'))); v=int(f(get(r,'to_node_id','to_node','v')))
    vol[(u,v)]=r
print('network links',len(links),'LinkMOE rows',len(rows))
for col in ['vol_h17','vol_h18','vol_h19','vol_h20','total_link_volume','volume']:
    if rows and col in rows[0]:
        vals=[f(r[col]) for r in rows]
        print(col,'sum',round(sum(vals)),'nonzero links',sum(x>0 for x in vals),f"{sum(x>0 for x in vals)/len(vals)*100:.1f}%",'max',max(vals))
# coverage by link type using h18 and total
totcol='total_link_volume' if 'total_link_volume' in rows[0] else 'vol_h18'
by=collections.defaultdict(list)
for l in links:
    u=int(f(get(l,'from_node_id'))); v=int(f(get(l,'to_node_id')))
    t=get(l,'link_type_name','link_type','facility_type','type') or '?'
    r=vol.get((u,v))
    by[t].append((f(r['vol_h18']) if r and 'vol_h18' in r else 0, f(r[totcol]) if r else 0))
for t,vals in sorted(by.items(),key=lambda x:-len(x[1])):
    h=[a for a,b in vals]; tt=[b for a,b in vals]
    print(t,len(vals),'h18 nonzero',f"{sum(x>0 for x in h)/len(h)*100:.1f}%",'total nonzero',f"{sum(x>0 for x in tt)/len(tt)*100:.1f}%",'h18 mean',round(statistics.mean(h),1),'p95',round(sorted(h)[int(.95*len(h))-1]),'max',round(max(h)))
