"""Candidate scoring. Only information available when making a note is allowed here."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import torch, numpy as np
from torch import nn
from safetensors.torch import load_file
from transformers import BertModel,BertConfig
from prepare import ROOT,cfg,read,pool
# This mapping is one-to-one with the original notes.FEATS, in its original order.
NAMES='coverage present backup rare excess later opposite near reverse uncertain border recent early count balance rim'.split()
vocab={word:i for i,word in enumerate((ROOT/'base/vocab.txt').read_text().splitlines())}
def tokens(x):
    assert len(x)==16
    return ['[CLS]']+[w for k,v in zip(NAMES,x) for w in (k,str(v))]+['[SEP]']
def encode(features):
    # All words and digits are individual WordPiece entries. No out-of-vocabulary tokens.
    return torch.tensor([[vocab[w] for w in tokens(x)] for x in features],dtype=torch.long)
class Ranker(nn.Module):
    def __init__(self,kind='ft'):
        super().__init__()
        if kind=='random':
            self.encoder=BertModel(BertConfig.from_json_file(str(ROOT/'base/config.json')),add_pooling_layer=False)
        else:
            self.encoder,info=BertModel.from_pretrained(str(ROOT/'base'),local_files_only=True,
                    use_safetensors=True,add_pooling_layer=False,output_loading_info=True)
            assert not info['missing_keys'] and not info['mismatched_keys']
        if kind=='frozen':self.encoder.requires_grad_(False)
        self.head=nn.Linear(128,1,bias=False)
    def forward(self,ids):
        h=self.encoder(input_ids=ids).last_hidden_state[:,0,:]
        return self.head(h).squeeze(-1)
def from_file(path):
    m=Ranker()
    m.load_state_dict(load_file(str(path),device='cpu'),strict=True)
    return m.eval()
@torch.no_grad()
def score_features(model,features):
    keys=list(dict.fromkeys(tuple(f) for f in features))
    if not keys:return np.array([])
    model.eval()
    scores=torch.cat([model(x) for x in encode(keys).split(256)]).tolist()
    cache=dict(zip(keys,scores))
    return np.array([cache[tuple(v)] for v in features])
def original_score(option,w):
    return round(sum(a*b for a,b in zip(option['x'],w)),10)
def choose_once(obs,model):
    """Teaching API: no case ID or future source notice is required."""
    choices=pool({'obs':obs},True)
    values=score_features(model,[item['x'] for item in choices])
    return choices[int(np.argmax(values))],choices,values
