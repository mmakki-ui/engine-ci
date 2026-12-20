#!/usr/bin/env python3
# shim_launch.py - U-B3b-3 desk tool: copy a .cu file and turn every  kernel<<<grid, block, 0, stream>>>(args);  into  SHIM_LAUNCH(kernel, grid, block, args);
# (cuda_runtime.h of this folder defines SHIM_LAUNCH). Optional: --ns-old renames the namespace strata::kernels of the copy to strata::kernels::old, so that the
# frozen text of the old file and the new file can be linked into one program.
# usage: python3 -I -B shim_launch.py in.cu out.cpp [--ns-old]
import re, sys

def split_top(s):
    parts, depth, cur = [], 0, ''
    for ch in s:
        if ch in '([{': depth += 1
        if ch in ')]}': depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur); cur = ''
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts]

def main():
    src, dst = sys.argv[1], sys.argv[2]
    old = '--ns-old' in sys.argv
    t = open(src, encoding='utf-8').read()
    out, pos, n = '', 0, 0
    pat = re.compile(r'([A-Za-z_]\w*(?:<[^<>;]*>)?)\s*<<<')
    while True:
        m = pat.search(t, pos)
        if not m:
            out += t[pos:]
            break
        out += t[pos:m.start()]
        cfg_start = m.end()
        cfg_end = t.index('>>>', cfg_start)
        cfg = split_top(t[cfg_start:cfg_end])
        p = t.index('(', cfg_end)
        depth, q = 0, p
        while True:
            if t[q] == '(': depth += 1
            elif t[q] == ')':
                depth -= 1
                if depth == 0: break
            q += 1
        args = t[p + 1:q]
        out += 'SHIM_LAUNCH(%s, %s, %s, %s)' % (m.group(1), cfg[0], cfg[1], re.sub(r'\s+', ' ', args).strip())
        pos = q + 1
        n += 1
    if old:
        out = out.replace('namespace strata::kernels {', 'namespace strata::kernels::old {', 1)
        i = out.rindex('} // namespace strata::kernels')
        out = out[:i] + '} // namespace strata::kernels::old' + out[i + len('} // namespace strata::kernels'):]
    open(dst, 'w', encoding='utf-8').write(out)
    print('%s: %d launches rewritten' % (dst, n))

main()
