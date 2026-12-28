"""Streaming RNN-T decoding. Each input frame is consumed once. State is local to the stream."""
import numpy as np
from multi import Decoder
class Search(Decoder):
 def __init__(self,src,width=3,threshold=4.5,blank_bias=0.,threads=4):
  assert 1<=width<=8 and threshold>0
  self.width=width;self.threshold=threshold;self.blank_bias=blank_bias
  super().__init__(src,False,threads)
 def reset(self):
  super().reset()
  self.states={(): (self.u,self.h,self.c)}
  self.beams={():0.0}
 def _state(self,prefix):
  if prefix not in self.states:
   self.u,self.h,self.c=self.states[prefix[:-1]]
   self.step(prefix[-1]);self.states[prefix]=(self.u,self.h,self.c)
  return self.states[prefix]
 def _trim(self,paths,floor=-np.inf):
  if not paths:return {}
  floor=max(floor,max(paths.values())-self.threshold)
  return {p:paths[p] for p in sorted(paths,key=paths.get,reverse=True)[:self.width] if paths[p]>=floor}
 def decode(self,frames):
  if self.width==1:
   if not self.blank_bias:return super().decode(frames)
   for frame in frames:
    for _ in range(10):
     a=self.net['joiner'].run(None,{'encoder_outputs':frame.reshape(1,1024,1),'decoder_outputs':self.u})[0].reshape(-1)
     a[self.blank]+=self.blank_bias;idx=int(a.argmax())
     if idx==self.blank:break
     self.ids.append(idx);self.step(idx)
   return
  for frame in frames:
   # Separate blank-terminated paths from competing same-frame label expansions.
   active=self.beams;done={}
   for depth in range(11):
    if not active:break
    more={}
    for prefix,prior in active.items():
     u=self._state(prefix)[0]
     a=self.net['joiner'].run(None,{'encoder_outputs':frame.reshape(1,1024,1),'decoder_outputs':u})[0].reshape(-1)
     a[self.blank]+=self.blank_bias
     a-=a.max()
     z=prior-float(np.log(np.exp(a).sum()))
     blank=z+float(a[self.blank])
     done[prefix]=float(np.logaddexp(done.get(prefix,-np.inf),blank))
     if depth==10 or z<max(done.values())-self.threshold:continue
     a[self.blank]=-np.inf
     # Near-best labels only. Repeated argmax is cheap for small beam widths.
     for j in range(self.width):
      idx=int(a.argmax());score=z+float(a[idx])
      if score<max(z,max(done.values()))-self.threshold:break
      more[prefix+(idx,)]=score
      a[idx]=-np.inf
    active=self._trim(more,max(done.values())-self.threshold)
   self.beams=self._trim(done)
   self.states={p:self.states[p] for p in self.beams}
  self.ids=list(max(self.beams,key=self.beams.get))
