"""Streaming CPU inference for V7. Feed mono 16 kHz float32 samples. Reset at utterance boundaries."""
from pathlib import Path
import sys,os,re,json
import numpy as np
here=Path(os.environ['V7_MODEL_DIR'])
import onnxruntime as ort
import sentencepiece as spm
def session(path,threads):
 opt=ort.SessionOptions()
 opt.intra_op_num_threads=threads
 opt.inter_op_num_threads=1
 opt.add_session_config_entry("session.intra_op.allow_spinning","0")
 return ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
class Decoder:
 def __init__(self,src,fp=False,threads=4):
  self.net={p:session((here/'fp32'/(p+'.onnx')) if fp else (src/(p+'.int8.onnx')),threads) for p in ['decoder','joiner']}
  self.sp=spm.SentencePieceProcessor(model_file=str(here/'tokenizer.model'))
  self.blank=self.sp.get_piece_size()
  assert self.blank==13087
  self.reset()
 def reset(self):
  self.h=self.c=np.zeros((2,1,640),np.float32)
  self.ids=[]
  self.step(self.blank)
 def step(self,idx):
  self.u,_,self.h,self.c=self.net['decoder'].run(None,{'targets':np.array([[idx]],np.int32),'target_length':np.array([1],np.int32),'states.1':self.h,'onnx::Slice_3':self.c})
 def decode(self,frames):
  for frame in frames:
   for _ in range(10):
    logits=self.net['joiner'].run(None,{'encoder_outputs':frame.reshape(1,1024,1),'decoder_outputs':self.u})[0]
    idx=int(logits.argmax())
    if idx==self.blank:break
    self.ids.append(idx)
    self.step(idx)
 def text(self):
  return re.sub(r'<[a-z]{2,3}[-_][A-Za-z]+>','',self.sp.decode(self.ids)).strip()
class ASR:
 def __init__(self,src,fp_enc=False,fp_head=False,threads=4):
  self.encoder=session(here/'fp32/encoder.onnx' if fp_enc else src/'encoder.int8.onnx',threads)
  self.head=Decoder(src,fp_head,threads)
  self.meta=self.encoder.get_modelmeta().custom_metadata_map
  with np.load(here/'frontend.npz') as z:
   self.fb=z['fb'][0];self.win=np.pad(z['window'],56)
  self.reset()
 def reset(self):
  self.buf=np.zeros(256,np.float32)
  self.last=None
  self.n=0;self.blocks=0;self.finished=False;self.frames=None
  self.head.reset()
  def z(k):return np.zeros((1,*(int(self.meta[f'cache_last_{k}_dim{i}']) for i in [1,2,3])),np.float32)
  self.ctx=dict(length=np.array([65],np.int64),cache_last_channel=z('channel'),cache_last_time=z('time'),cache_last_channel_len=np.array([0],np.int64),prompt_index=np.array([json.loads(self.meta['prompt_dictionary'])['de-DE']],np.int64))
 def feed(self,x,final=False):
  if self.finished:raise ValueError('reset() required')
  self.n+=len(x)
  if final:
   x=np.pad(x,(0,10560+256))
   self.finished=True
  if len(x):
   a=x.copy()
   if self.last is not None:a[0]-=np.float32(.97)*self.last
   a[1:]-=np.float32(.97)*x[:-1]
   self.last=x[-1]
   self.buf=np.concatenate([self.buf,a])
  while len(self.buf)>=64*160+512 and (not final or self.blocks<max(1,(self.n//160+66-9)//56)):
   windows=np.lib.stride_tricks.sliding_window_view(self.buf,512)[::160][:65]
   spec=np.fft.rfft(windows*self.win,axis=1)
   power=np.square(np.abs(spec)).astype(np.float32)
   mel=np.log(self.fb@power.T+np.float32(2**-24))
   y,_,c,t,l=self.encoder.run(None,dict(self.ctx,audio_signal=mel[None]))
   self.ctx.update(cache_last_channel=c,cache_last_time=t,cache_last_channel_len=l)
   frames=np.ascontiguousarray(y[0].T)
   self.head.decode(frames)
   if self.frames is not None:self.frames.append(frames)
   self.buf=self.buf[8960:]
   self.blocks+=1
  if final:assert self.blocks==max(1,(self.n//160+66-9)//56)
  return self.head.text()
