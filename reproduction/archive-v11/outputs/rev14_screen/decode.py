"""Parse this specific collection of numerical, protocol-4 model records as data."""
from dataclasses import dataclass
import math
from pathlib import Path
import pickletools
import re
import sys
import numpy as np

CODE = Path(__file__).resolve().parents[1] / 'exp1_revision_runs/code'
sys.path.insert(0,str(CODE))
from model import SyntheticGeneratorModel
from distribution.document import WordPosDistribution, WordDistribution, SentenceDistribution, ParagraphDistribution, DocumentDistribution
from distribution.general import CategoricalDistribution, MarkovDistribution, PoissonDistribution, GaussianDistribution, PositiveGaussianMixtureDistribution

CLASSES = {
    SyntheticGeneratorModel: 'pos_list pos_word_dist_count wordpos_dists root_document_distribution',
    WordPosDistribution: 'word_distribution pos_distribution wordset_size pos_word_dists',
    WordDistribution: 'character_markov_dist length_dist',
    SentenceDistribution: 'wordpos_dist_distribution pos_markov_dist length_dist',
    ParagraphDistribution: 'length_dist text_distribution',
    DocumentDistribution: 'length_dist text_distribution name derivations',
    CategoricalDistribution: 'states probabilities _cdf',
    MarkovDistribution: 'states initial_distribution transition_distributions final_state_index',
    PoissonDistribution: 'lam',
    GaussianDistribution: 'mean variance',
    PositiveGaussianMixtureDistribution: 'gaussian_dist_distribution'}
ALLOWED = {(cls.__module__,cls.__name__):cls for cls in CLASSES}
ARRAY = ('numpy','ndarray')
DTYPE = ('numpy','dtype')
FACTORY = ('numpy._core.multiarray','_reconstruct')
BASE = Path(__file__).resolve().parents[2]
MARK = object()

@dataclass
class Token:
    name:tuple

@dataclass
class Record:
    name:tuple
    fields:object=None


def load_state(raw):
    if len(raw)>1024*1024: raise ValueError('Unexpected archive byte count')
    stack, memo, records = [],[],[]
    for opcode,arg,pos in pickletools.genops(raw):
        name = opcode.name
        if name == 'PROTO':
            assert arg==4
        elif name == 'FRAME':
            assert 0<arg<=len(raw)
        elif name in {'SHORT_BINUNICODE','BINFLOAT','BININT','BININT1','BININT2',
                      'BINBYTES','SHORT_BINBYTES'}:
            if name=='BINFLOAT': assert math.isfinite(arg)
            stack.append(arg)
        elif name in ('NEWFALSE','NEWTRUE','NONE','EMPTY_TUPLE','MARK'):
            stack.append({'NEWFALSE':False,'NEWTRUE':True,'NONE':None,'EMPTY_TUPLE':(),'MARK':MARK}[name])
        elif name=='EMPTY_LIST': stack.append([])
        elif name=='EMPTY_DICT': stack.append({})
        elif name=='MEMOIZE': memo.append(stack[-1])
        elif name in ('BINGET','LONG_BINGET'): stack.append(memo[arg])
        elif name=='STACK_GLOBAL':
            sym=tuple(stack[-2:])
            del stack[-2:]
            assert sym in ALLOWED or sym in (ARRAY,DTYPE,FACTORY), sym
            stack.append(Token(sym))
        elif name=='NEWOBJ':
            args=stack.pop()
            tok=stack.pop()
            assert isinstance(tok,Token) and tok.name in ALLOWED and args==()
            node=Record(tok.name)
            stack.append(node)
            records.append(node)
        elif name in ('TUPLE1','TUPLE3'):
            count=int(name[-1]); args=tuple(stack[-count:]); del stack[-count:]
            stack.append(args)
        elif name in ('TUPLE','APPENDS','SETITEMS'):
            ix=next(i for i in range(len(stack)-1,-1,-1) if stack[i] is MARK)
            items=stack[ix+1:]; del stack[ix:]
            if name=='TUPLE': stack.append(tuple(items))
            elif name=='APPENDS':
                assert type(stack[-1]) is list
                stack[-1].extend(items)
            else:
                assert type(stack[-1]) is dict and len(items)%2==0
                for key,val in zip(items[::2],items[1::2]):
                    assert type(key) is str and key not in stack[-1]
                    stack[-1][key]=val
        elif name=='APPEND':
            value=stack.pop()
            assert type(stack[-1]) is list
            stack[-1].append(value)
        elif name=='SETITEM':
            val=stack.pop(); key=stack.pop()
            assert type(stack[-1]) is dict and type(key) is str and key not in stack[-1]
            stack[-1][key]=val
        elif name=='REDUCE':
            args=stack.pop(); tok=stack.pop()
            if tok.name==FACTORY:
                cls,shape,ct=args
                assert isinstance(cls,Token) and cls.name==ARRAY and shape==(0,) and ct==b'b'
                stack.append(Record(ARRAY))
            elif tok.name==DTYPE:
                assert args==('f8',False,True)
                stack.append(Record(DTYPE))
            else: raise ValueError(tok)
        elif name=='BUILD':
            fields=stack.pop(); node=stack[-1]
            assert isinstance(node,Record) and node.fields is None
            if node.name==DTYPE:
                assert fields==(3,'<',None,None,None,-1,-1,0)
                node.fields='<f8'
            elif node.name==ARRAY:
                ver,shape,dt,fort,buf=fields
                assert ver==1 and type(shape) is tuple and len(shape)==1 and 0<shape[0]<=2000
                assert dt.name==DTYPE and dt.fields=='<f8' and fort is False and type(buf) is bytes
                assert len(buf)==8*shape[0]
                node.fields=np.frombuffer(buf,dtype='<f8').copy()
                assert np.isfinite(node.fields).all()
            else:
                assert type(fields) is dict and set(fields)==set(CLASSES[ALLOWED[node.name]].split()),(node.name,list(fields))
                node.fields=fields
        elif name=='STOP':
            assert len(stack)==1 and pos+1==len(raw)
            break
        else: raise ValueError('Unsupported opcode: '+name)
    root=stack[0]; assert root.name==(SyntheticGeneratorModel.__module__,SyntheticGeneratorModel.__name__)
    cache={}
    def convert(v):
        if isinstance(v,Record) and v.name==ARRAY: return v.fields
        if isinstance(v,(str,int,float,bool,type(None))):return v
        if id(v) in cache: return cache[id(v)]
        if isinstance(v,Record):
            assert v.name in ALLOWED and type(v.fields) is dict
            obj=object.__new__(ALLOWED[v.name]); cache[id(v)]=obj
            obj.__dict__.update({key:convert(item) for key,item in v.fields.items()});return obj
        if isinstance(v,list):
            result=[];cache[id(v)]=result;result.extend(convert(item) for item in v);return result
        if isinstance(v,dict):
            result={};cache[id(v)]=result;result.update({key:convert(item) for key,item in v.items()});return result
        raise ValueError(type(v))
    tree=convert(root)
    errs=[]
    for rec in records:
        if rec.name[1]=='CategoricalDistribution':
            obj=cache[id(rec)]
            p=obj.probabilities
            assert len(p)==len(obj.states) and min(p)>=0 and abs(sum(p)-1)<2e-5
            fresh=p.cumsum()
            errs.append((obj,float(np.max(np.abs(obj._cdf-fresh)))))
            obj._cdf=fresh
    seen=set()
    def inspect(v):
        if id(v) in seen: return
        seen.add(id(v))
        if type(v) in CLASSES:
            for field in vars(v).values(): inspect(field)
        elif isinstance(v,list):
            for field in v: inspect(field)
        elif isinstance(v,dict):
            for field in v.values(): inspect(field)
    def visit(n):
        if n.derivations:
            for child in n.derivations: visit(child)
        else: inspect(n)
    visit(tree.root_document_distribution)
    reached=[err for obj,err in errs if id(obj) in seen]
    return tree,dict(total_categoricals=len(errs),stale_all=sum(err>1e-12 for _,err in errs),
                     max_cache_residual_all=max(err for _,err in errs),
                     leaf_reachable_categoricals=len(reached),
                     stale_leaf_reachable=sum(err>1e-12 for err in reached),
                     max_cache_residual_leaf_reachable=max(reached))


def verify_description(tree, path):
    # Match the archived tabulate output ignoring only whitespace and header separator lines.
    # The portable local format emits the same numeric values at the original precision.
    import distribution.general as general
    renderer=general.tabulate
    def render(rows, headers=None, floatfmt=None, **kwargs):
        formatted=[list(map(str,headers))] if headers else []
        for row in rows:
            formatted.append([format(v,floatfmt) if floatfmt and isinstance(v,float) else str(v) for v in row])
        return '\n'.join(' '.join(cells) for cells in formatted)
    def normalize(raw):
        return ' '.join(token for line in raw.splitlines()
                        if not re.fullmatch(r'[\s-]+',line)
                        for token in line.split())
    try:
        general.tabulate=render
        reconstructed=normalize(tree.describe())
    finally:
        general.tabulate=renderer
    expected=normalize(path.read_text().split('Starting generation...')[0])
    if expected!=reconstructed:
        from itertools import zip_longest
        for i,(a,b) in enumerate(zip_longest(expected.split(),reconstructed.split())):
            if a!=b:
                raise ValueError(f'token {i}: expected {a!r}, reconstructed {b!r}')
    import hashlib
    return hashlib.sha256(reconstructed.encode()).hexdigest(),len(reconstructed.split())
