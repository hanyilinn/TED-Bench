"""Fixed, per-channel BayesShrink control without task-label selection."""
import numpy as np

def wavelet_bayes(x):
    import pywt
    x=np.asarray(x)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite input')
    flat=x.reshape(-1,x.shape[-1]); out=np.empty_like(flat,dtype=np.float32)
    # Vectorize independent traces in bounded chunks. No statistics cross rows.
    for i in range(0,len(flat),256):
        trace=flat[i:i+256].astype(np.float64)
        coeff=pywt.wavedec(trace,'db1',mode='symmetric',axis=-1)
        sigma=np.median(np.abs(coeff[-1]),axis=-1,keepdims=True)/0.6744897501960817
        result=[coeff[0]]
        for detail in coeff[1:]:
            var=np.maximum(np.mean(detail**2,axis=-1,keepdims=True)-sigma**2,0.0)
            threshold=np.divide(sigma**2,np.sqrt(var),out=np.full_like(var,np.inf),where=var>0)
            result.append(np.sign(detail)*np.maximum(np.abs(detail)-threshold,0.0))
        out[i:i+len(trace)]=pywt.waverec(result,'db1',mode='symmetric',axis=-1)[...,:x.shape[-1]]
    return out.reshape(x.shape)
