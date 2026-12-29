"""Check the exact upstream model. Only download when the base checkpoint is missing."""
from pathlib import Path
import hashlib, json
root = Path(__file__).resolve().parent
params = json.loads((root/'prior_protocol.json').read_text())
dest = root/'base/model.safetensors'
expected = '7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414'
def verify(data):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Unexpected base model. Check the revision and weights.')
if dest.exists():
    verify(dest.read_bytes())
else:
    from huggingface_hub import hf_hub_download
    upstream = Path(hf_hub_download(repo_id=params['pretrained'],filename=dest.name,revision=params['revision']))
    buf = upstream.read_bytes()
    verify(buf)
    dest.write_bytes(buf)
print('Verified',params['pretrained'],params['revision'],expected)
