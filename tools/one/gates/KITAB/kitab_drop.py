#!/usr/bin/env python3
"""kitab_drop.py DIR.. (unit KIT-AB, 14 Dec 2026). ASD-STE100. The page-cache drop before each engine start (CORE-REDESIGN-14dec.md
section 7, row KIT-AB): for each file under the folders, `dd if=FILE iflag=nocache count=0` (no root; no engine runs then). The proof of
the drop: count the pages that stay, before and after (mincore; the kernel gives true values for a file that the caller owns or can write).
Print one line: files, GB, resident GB before and after."""
import ctypes, mmap, os, subprocess, sys

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
PAGE = mmap.PAGESIZE
MAP_FAILED = ctypes.c_void_p(-1).value


def resident(path):
    """bytes of the file in the page cache; None when a call fails"""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        size = os.fstat(fd).st_size
        if size == 0:
            return 0
        a = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if a is None or a == MAP_FAILED:
            return None
        n = (size + PAGE - 1) // PAGE
        vec = ctypes.create_string_buffer(n)
        rc = libc.mincore(a, size, vec)
        libc.munmap(a, size)
        return min((n - vec.raw[:n].count(b"\0")) * PAGE, size) if rc == 0 else None
    finally:
        os.close(fd)


def files(dirs):
    seen = set()
    for d in dirs:
        for root, _, names in os.walk(d, followlinks=True):
            for name in names:
                p = os.path.realpath(os.path.join(root, name))
                if p not in seen and os.path.isfile(p):
                    seen.add(p)
                    yield p


def main(dirs):
    nf = total = before = after = failed = 0
    unknown = []
    for p in files(dirs):
        b = resident(p)
        if subprocess.run(["dd", "if=" + p, "iflag=nocache", "count=0", "status=none"]).returncode != 0:
            failed += 1
        a = resident(p)
        nf += 1
        total += os.path.getsize(p)
        if a is None or b is None:
            unknown.append(p)
        else:
            before += b
            after += a
    for p in unknown[:5]:
        print("unknown: %s" % p)
    print("page cache drop: %d files, %.1f GB; resident before %.2f GB, after %.3f GB; %d dd failed, %d unknown"
          % (nf, total / 1e9, before / 1e9, after / 1e9, failed, len(unknown)))
    return 0 if nf and not failed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
