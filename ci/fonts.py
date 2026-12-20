"""Restore only the upstream test font fixtures after checkout, outside the public commit."""
import base64,hashlib,io,json,re,tarfile,urllib.request
from pathlib import Path
folder=Path('terminal/serve/web/vendor/katex')
pin=json.loads((folder/'PROVENANCE.json').read_bytes())
url='https://registry.npmjs.org/katex/-/katex-0.19.0.tgz'
if pin['url']!=url:raise ValueError('review package')
with urllib.request.urlopen(url,timeout=60) as response:data=response.read(2000000)
if ('sha512-'+base64.b64encode(hashlib.sha512(data).digest()).decode()!=pin['integrity']
    or hashlib.sha256(data).hexdigest()!='d8e49f2fea6eeed7cdae2cf4fd48e2f1d348758aa9e5740715e4533c2c96d1ee'):
    raise ValueError('package integrity')
with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as pkg:
    for name,expected in pin['sha256'].items():
        p=folder/name
        if not p.is_file():
            if not re.fullmatch(r'LICENSE|dist/katex\.min\.js|dist/fonts/KaTeX_[\w-]+\.woff2',name):raise ValueError()
            item=pkg.getmember('package/'+name)
            if not item.isfile():raise ValueError()
            b=pkg.extractfile(item).read()
            if hashlib.sha256(b).hexdigest()!=expected:raise ValueError()
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(b)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise ValueError('asset integrity')

# Reconstruct the four template-only inputs in runner scratch checkout.
import gzip
for path in Path('terminal/tools/qwen4_intake_fixtures').glob('*.jinja'):
    if path.name.endswith('chat_template.jinja'):continue
    payload={'files':[{'metadata':{'tokenizer.chat_template':path.read_text()}}]}
    path.with_suffix('.json.gz').write_bytes(gzip.compress(json.dumps(payload).encode(),mtime=0))

import os
if os.environ.get("WEBTEST_MODULES"):
    # Web UI test fixtures only. The test files and production server stay unchanged.
    web=Path('terminal/serve/web')
    outfit='https://registry.npmjs.org/@fontsource-variable/outfit/-/outfit-5.3.1.tgz'
    with urllib.request.urlopen(outfit,timeout=60) as response:bundle=response.read(90000)
    if hashlib.sha256(bundle).hexdigest()!='12354ed63fd9dba1a72937eef81a64980adc72891c116825862e33f5513f1a44':
        raise ValueError('Outfit package')
    with tarfile.open(fileobj=io.BytesIO(bundle),mode='r:gz') as archive:
        for face,sha in [('latin','6c18d579fd87c3776be068b762cbc83fde3acb543d49eabd3ade842eb987e887'),
                         ('latin-ext','0f53d1c03b3918d744a843b5039001ee31695ca1e255e3914188df81beb461e9')]:
            font=archive.extractfile(f'package/files/outfit-{face}-wght-normal.woff2').read()
            if hashlib.sha256(font).hexdigest()!=sha:raise ValueError('Outfit fixture')
            (web/'fonts').mkdir(exist_ok=True)
            (web/'fonts'/f'outfit-{face}-wght.woff2').write_bytes(font)
