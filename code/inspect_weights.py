"""Проверка состава FP16/Q5_0 GGML-файлов без загрузки модели в RAM."""
import json
import math
import struct
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'experiment'


def inspect(path):
    tensors=[]
    with path.open('rb') as f:
        header=struct.unpack('<12i',f.read(48))
        n_mel,n_fft=struct.unpack('<2i',f.read(8))
        f.seek(4*n_mel*n_fft,1)
        n_vocab,=struct.unpack('<i',f.read(4))
        for _ in range(n_vocab):
            length,=struct.unpack('<i',f.read(4));f.seek(length,1)
        while raw:=f.read(12):
            n_dims,length,kind=struct.unpack('<3i',raw)
            shape=struct.unpack('<'+'i'*n_dims,f.read(4*n_dims))
            name=f.read(length).decode()
            n=math.prod(shape)
            block,block_bytes={0:(1,4),1:(1,2),6:(32,22)}[kind]
            assert n%block==0
            size=n//block*block_bytes
            tensors.append(dict(name=name,shape=list(shape),type=kind,parameters=n,bytes=size))
            f.seek(size,1)
        assert f.tell()==path.stat().st_size
    counts=Counter();params=Counter();sizes=Counter()
    for t in tensors:
        counts[str(t['type'])]+=1;params[str(t['type'])]+=t['parameters'];sizes[str(t['type'])]+=t['bytes']
    return {'header':header,'tensor_count':len(tensors),'parameter_count':sum(params.values()),
        'tensor_counts_by_type':dict(counts),'parameters_by_type':dict(params),
        'payload_bytes_by_type':dict(sizes),'file_bytes':path.stat().st_size,'tensors':tensors}


if __name__=='__main__':
    a=inspect(ROOT/'models/ggml-large-v3.bin');b=inspect(ROOT/'models/ggml-large-v3-q5_0.bin')
    assert [(x['name'],x['shape']) for x in a['tensors']]==[(x['name'],x['shape']) for x in b['tensors']]
    assert a['parameter_count']==b['parameter_count']
    out={'type_names':{'0':'FP32','1':'FP16','6':'Q5_0'},'fp16':a,'q5_0':b}
    (ROOT/'provenance/weight_inventory.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    for variant,record in [('fp16',a),('q5_0',b)]:
        print(variant,{k:v for k,v in record.items() if k not in ('header','tensors')})
