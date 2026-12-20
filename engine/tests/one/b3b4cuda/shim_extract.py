#!/usr/bin/env python3
# shim_extract.py - U-B3b-4 desk tool: cut the REAL GDN conv kernel text (gdn_conv_l2_body and gdn_conv_l2_multi_kernel) out of verify_kernels.cu, so the emulator test
# compiles the text of the .cu file. usage: python3 -I -B shim_extract.py verify_kernels.cu out.inc
import sys
t = open(sys.argv[1], encoding='utf-8').read()
a = t.index('__device__ __forceinline__ void gdn_conv_l2_body')
b = t.index('__global__ void gdn_conv_commit_kernel')
open(sys.argv[2], 'w', encoding='utf-8').write(t[a:b])
print('%s: %d bytes of kernel text' % (sys.argv[2], b - a))
