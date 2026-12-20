"""Cut the fixture of unit U8 FLOW-LIFT from the read trace of record.
The trace: desk/qwen4/box-steps-14dec-kitab/kitab-a-1/run-W1A/a.u1.read-trace.tsv (writer: ds4_read_trace.hpp at 5438bda, lines 355-367).
Kept: the first NL layers of each of the 3 reads. Kept columns (the values are copied, the time columns are dropped):
  L  req run k il T kv lb le n_spec n_unpicked
  I  req run idx il e kind spec unpicked bytes lent
  B  req run il a b rows          (a batch of streamed experts: items a .. b-1)
  V  req run il a b rows          (a VRAM share: slots a .. b-1)
"""
import hashlib, sys
src, out, nl = sys.argv[1], sys.argv[2], int(sys.argv[3])
raw = open(src, "rb").read()
sha = hashlib.sha256(raw).hexdigest()
hdr = []
keep_il = set(range(nl))
rows = []
for ln in raw.decode().split("\n"):
    if not ln:
        continue
    f = ln.split("\t")
    t = f[0]
    if t.startswith("#"):
        hdr.append(ln)
        continue
    if t == "L":
        req, run, k, il, T, kv = f[1:7]
        if int(il) in keep_il:
            rows.append(("L", [req, run, k, il, T, kv, f[15], f[16], f[17], f[18]]))
    elif t == "I":
        if int(f[4]) in keep_il:
            rows.append(("I", [f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[17]]))
    elif t in ("B", "V"):
        if int(f[3]) in keep_il:
            rows.append((t, [f[1], f[2], f[3], f[4], f[5], f[6]]))
with open(out, "w", newline="\n") as o:
    o.write("# FLOW-LIFT fixture: the first %d layers of each read of the read trace of record (3 reads: requests 2, 4, 6).\n" % nl)
    o.write("# source: desk/qwen4/box-steps-14dec-kitab/kitab-a-1/run-W1A/a.u1.read-trace.tsv sha256 %s\n" % sha)
    for h in hdr[:1]:
        o.write(h + "\n")
    o.write("# columns (values copied, the time columns dropped): L req run k il T kv lb le n_spec n_unpicked | I req run idx il e kind spec unpicked bytes lent | B or V req run il a b rows\n")
    for t, v in rows:
        o.write(t + "\t" + "\t".join(v) + "\n")
print("rows", len(rows), "sha256", sha)
