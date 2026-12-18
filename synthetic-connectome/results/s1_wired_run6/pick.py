import json,glob,sys
sc={}
for v in ("clip","detach"):
    a=[json.load(open(f))["test_accuracy"] for f in glob.glob(f"s1h_*_{v}_n8000_s*.json")]
    sc[v]=sum(a)/max(len(a),1)
print(max(sc,key=sc.get)); print(sc,file=sys.stderr)
