"""Decoder for Cuban normative EEG database (.NRM) files.

Upstream data + reference implementation:
    https://github.com/CCC-members/QEEGT-Toolbox
    pinned commit a455723e892936abb18a2e2abeaa51c31ac3b402 (pinned 2026-07-24)

The binary format handled here is not documented upstream; it was
reverse-engineered from the MATLAB readers in that toolbox — specifically
readnrmcba.m (broad-band norms), readnrmcbe.m (narrow-band norms), descomp.m
(the byte-delta spectrum decompression) and int2real.m -- all four live under
norms_coefficients/ in the upstream tree. Those upstream MATLAB files are
GPLv3, as are the .NRM binaries themselves. Neither is vendored into
this repository: the norms are fetched on demand into a gitignored cache by
fetch_norms.py, and only this independent Python decoder is tracked here.

Norm files are resolved through fetch_norms.norm_path(), so functions below
accept either a bare norm filename (e.g. "A_AVR_PG_BB_.NRM") or an explicit
path. Run fetch_norms.py first to populate the cache.
"""

import numpy as np, os, sys
from pathlib import Path

try:  # imported as part of the scripts.qeegt package
    from .fetch_norms import CACHE_DIR, norm_path as _cache_norm_path
except ImportError:  # run or imported as a standalone module
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fetch_norms import CACHE_DIR, norm_path as _cache_norm_path


def resolve(fn):
    """Resolve `fn` to a real .NRM path.

    A bare filename with no directory component is looked up in the fetched
    norm cache; anything else is treated as an explicit path and used as-is.
    """
    p = Path(fn)
    if p.parent == Path('.'):
        return _cache_norm_path(p.name)
    return p


def read_bb(fn):
    raw = open(resolve(fn),'rb').read()
    magic = raw[:100].split(b'\x00')[0].decode('latin1')
    off=100
    v = np.frombuffer(raw, '<i2', count=6, offset=off); off+=12
    state,pgcorrect,nvar,nages,nbandas,ncols = [int(x) for x in v]
    bi = np.frombuffer(raw,'<i2',count=nbandas*ncols,offset=off).reshape(ncols,nbandas).T  # MATLAB col-major
    off += nbandas*ncols*2
    freqres = float(np.frombuffer(raw,'<f4',count=1,offset=off)[0]); off+=4
    ages = np.frombuffer(raw,'<f4',count=nages,offset=off).copy(); off+=nages*4
    ptrbase = off
    blk = (3*nbandas-1)*nvar*2   # floats per age
    exp_size = ptrbase + nages*blk*4
    arrs={}
    per_age={}
    for a in range(nages):
        p = ptrbase + a*blk*4
        cur={}
        for name, ncol in [('mnPA',nbandas),('sdPA',nbandas),('mnPR',nbandas-1),('sdPR',nbandas-1),('mnFM',nbandas),('sdFM',nbandas)]:
            cur[name]=np.frombuffer(raw,'<f4',count=nvar*ncol,offset=p).reshape(ncol,nvar).T.copy()
            p += nvar*ncol*4
        per_age[a]=cur
    return dict(magic=magic,header=raw[:100],state=state,pgcorrect=pgcorrect,nvar=nvar,nages=nages,
                nbandas=nbandas,ncols=ncols,band_index=bi,freqres=freqres,logages=ages,
                filesize=len(raw),exp_size=exp_size,per_age=per_age)

def read_nb(fn):
    raw = open(resolve(fn),'rb').read()
    magic = raw[:100].split(b'\x00')[0].decode('latin1')
    off=100
    v = np.frombuffer(raw,'<i2',count=5,offset=off); off+=10
    state,pgcorrect,nvar,nages,nfreqs = [int(x) for x in v]
    freqres=float(np.frombuffer(raw,'<f4',count=1,offset=off)[0]); off+=4
    ages=np.frombuffer(raw,'<f4',count=nages,offset=off).copy(); off+=nages*4
    freqsHz=np.frombuffer(raw,'<f4',count=nfreqs,offset=off).copy(); off+=nfreqs*4
    ptrbase=off
    exp = ptrbase + 6*nages*nvar*4 + 2*nages*nvar*(nfreqs-1)
    return dict(magic=magic,state=state,pgcorrect=pgcorrect,nvar=nvar,nages=nages,nfreqs=nfreqs,
                freqres=freqres,logages=ages,freqsHz=freqsHz,filesize=len(raw),exp_size=exp,ptrbase=ptrbase,raw=raw)

def descomp(minv,maxv,firstv,cdif):
    nf,nc = cdif.shape; nc+=1
    X=np.zeros((nf,nc))
    X[:,0]=firstv
    X[:,1:]= minv[:,None] + cdif*(maxv-minv)[:,None]/255.0
    return np.cumsum(X,axis=1)

def nb_at_age(d, age):
    raw=d['raw']; nvar=d['nvar']; nages=d['nages']; nfreqs=d['nfreqs']; pb=d['ptrbase']
    ai = int(np.argmin(np.abs(d['logages']-np.log(age))))
    def blk(k):
        p = pb + k*nages*nvar*4 + ai*nvar*4
        return np.frombuffer(raw,'<f4',count=nvar,offset=p).astype(np.float64)
    minmed,maxmed,minstd,maxstd,fvmed,fvstd = [blk(k) for k in range(6)]
    p = pb + 6*nages*nvar*4 + 2*ai*nvar*(nfreqs-1)
    cdifmed=np.frombuffer(raw,'u1',count=nvar*(nfreqs-1),offset=p).reshape(nfreqs-1,nvar).T.astype(float)
    p += nvar*(nfreqs-1)
    cdifstd=np.frombuffer(raw,'u1',count=nvar*(nfreqs-1),offset=p).reshape(nfreqs-1,nvar).T.astype(float)
    return descomp(minmed,maxmed,fvmed,cdifmed), descomp(minstd,maxstd,fvstd,cdifstd), ai
