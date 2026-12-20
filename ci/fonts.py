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
