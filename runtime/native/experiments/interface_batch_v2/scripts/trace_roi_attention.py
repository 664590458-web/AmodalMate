"""Read-only cross-attention observer. No conditioning, RNG, or output changes."""
import numpy as np,torch,torch.nn.functional as F
from PIL import Image

class ROITrace:
 def __init__(self,out,mask,save_json):
  self.out=out;self.mask=mask;self.save_json=save_json;self.handles=[];self.states={};self.records=[]
 def attach(self,model,stage,resolution):
  grid=resolution//16
  masks=[self.mask,self.mask.transpose(Image.Transpose.ROTATE_180),self.mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
  masks=[torch.from_numpy(np.array(m.resize((resolution,resolution),Image.Resampling.NEAREST),dtype=np.float32)/255)[None,None] for m in masks]
  weights=torch.cat([F.avg_pool2d(m,16,16).flatten()[:,None] for m in masks],1)
  # Fifth diagnostic column sums all special tokens; fourth sums image patch tokens.
  W=torch.zeros((5+grid*grid,5),dtype=torch.float32);W[5:,:3]=weights;W[5:,3]=1;W[:5,4]=1
  state={'conditional_calls':0,'active':False};self.states[stage]=state
  def flow_pre(mod,args):
   cond=args[2];positive=bool(cond[0,0].abs().sum().item()>0)
   state['active']=False
   if positive:
    call=state['conditional_calls'];state['conditional_calls']+=1;state.update(active=call in [5,8,11],step=call,t=float(args[1][0].item()))
  self.handles.append(model.register_forward_pre_hook(flow_pre))
  indices=sorted(set([0,len(model.blocks)//2,len(model.blocks)-1]))
  for layer in indices:
   def capture(mod,args,layer=layer):
    if not state['active']:return
    with torch.no_grad():
     x,ctx=args[:2];q=mod._reshape_chs(mod._linear(mod.to_q,x),(mod.num_heads,-1));kv=mod._fused_pre(mod._linear(mod.to_kv,ctx),2);k,_=kv.unbind(dim=-3)
     if mod.qk_rms_norm:q=mod.q_rms_norm(q);k=mod.k_rms_norm(k)
     q=q.feats.detach();k=k[0].detach();assert k.shape[0]==len(W),(k.shape,W.shape)
     kt=k.permute(1,2,0).float();wg=W.to(q.device);values=[]
     for start in range(0,len(q),128):
      logits=torch.matmul(q[start:start+128].permute(1,0,2).float(),kt)*(q.shape[-1]**-.5)
      prob=logits.softmax(-1);value=torch.matmul(prob,wg).permute(1,0,2)
      assert torch.max(abs(value[:,:,3]+value[:,:,4]-1)).item()<2e-5
      values.append(value.cpu().numpy())
     mass=np.concatenate(values);path=self.out/f'{stage}_step{state["step"]:02d}_layer{layer:02d}.npz'
     np.savez_compressed(path,coords=x.coords.detach().cpu().numpy(),mass=mass,mask_patch_fraction=weights.mean(0).numpy())
     row={'file':path.name,'stage':stage,'image_resolution':resolution,'latent_grid':grid,'step_index':state['step'],'t':state['t'],'layer':layer,'heads':q.shape[1],'query_count':len(q),'image_tokens':grid*grid,'special_tokens':5};self.records.append(row);self.save_json(self.out/'records.json',self.records);print('ROI_TRACE',row,flush=True)
   self.handles.append(model.blocks[layer].cross_attn.register_forward_pre_hook(capture))
 def close(self):
  for h in self.handles:h.remove()
