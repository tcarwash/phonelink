"""Incremental causal neural core, with an exact batch-equivalence check.

The caller supplies one frontend feature frame per 20 ms. This is a
compute benchmark only, not an end-to-end streaming radio receiver.
"""
import argparse, time
import numpy as np
import torch
from torch.nn import functional as F
from phonetic_rx import TokenRx,FEATURE_DIM,HOP_RX,FS

class TokenStream:
    def __init__(self, model):
        self.model=model.eval()
        self.reset()
    def reset(self):
        p=next(self.model.parameters())
        self.x=p.new_zeros((1,FEATURE_DIM,4))
        self.c=p.new_zeros((1,96,2))
        self.h=None
    @torch.inference_mode()
    def step(self,frame):
        m=self.model
        x=torch.cat((self.x,frame.reshape(1,FEATURE_DIM,1)),dim=-1)
        self.x=x[:,:,1:].contiguous()
        u=m.norm(F.gelu(m.conv(x).transpose(1,2)))
        c=torch.cat((self.c,u.transpose(1,2)),dim=-1)
        self.c=c[:,:,1:].contiguous()
        v=F.gelu(m.conv2(c).transpose(1,2))
        v,self.h=m.gru(v,self.h)
        return m.out(v).log_softmax(-1).reshape(-1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",required=True)
    ap.add_argument("--frames",type=int,default=1000)
    a=ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    model=TokenRx().eval()
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True)["model"])
    features=torch.randn(a.frames,FEATURE_DIM)
    st=TokenStream(model)
    with torch.inference_mode():
        ref=model(features[None])[0]
        timings=[];got=[]
        for frame in features:
            t=time.perf_counter()
            got.append(st.step(frame))
            timings.append((time.perf_counter()-t)*1000)
    err=float((torch.stack(got)-ref).abs().max())
    assert err<1e-4,err
    print(f"{a.frames} frames: max abs logprob error={err:.6g}, "
          f"median={np.median(timings):.3f} ms, p95={np.percentile(timings,95):.3f} ms, "
          f"frame interval={1000*HOP_RX/FS:.1f} ms")
if __name__=="__main__":main()
