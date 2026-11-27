from pathlib import Path
import os
import sys
import time

from paths import PROJECT, digest, load, read, save


def mm(root, options):
    import numpy as np
    import torch
    from PIL import Image
    os.environ.update(FLUX_MODEL_PATH=os.environ['FLUX_MODEL_PATH'],
        FLUX_CONTROLNET_PATH=os.environ['FLUX_CONTROLNET_PATH'],
        FLUX_DEVICE='cuda:0',FLUX_CPU_OFFLOAD='1')
    from multi_agent.utils.inpaint_inputs import prepare_inpaint_inputs, resize_inpaint_inputs
    from api_server_flux_inpainting import _load_pipeline_if_needed
    from roi_tracking import prepare_observed_roi, record_mm_outputs
    prepare_observed_roi()
    destination=root/'outputs/mm'
    destination.mkdir(parents=True,exist_ok=False)
    seed,steps=options.get('seed',42),options.get('steps',28)
    visible=Image.open(root/'inputs/A_visible_white.png').convert('RGB')
    target=Image.open(root/'inputs/A_visible_mask.png').convert('L')
    mask=Image.open(root/'inputs/occluder_mask.png').convert('L')
    prepared=prepare_inpaint_inputs(visible,target,mask)
    for name,image in prepared.items():
        image.save(destination/(name+'.png'))
    base,edit=resize_inpaint_inputs(prepared['edit_image'],prepared['edit_mask'],(1024,1024))
    pipeline=_load_pipeline_if_needed()
    started=time.monotonic()
    prompt=options.get('prompt',(root/'inputs/prompt.txt').read_text().strip())
    image=pipeline(prompt=prompt,height=1024,width=1024,control_image=base,control_mask=edit,
        num_inference_steps=steps,generator=torch.Generator(device='cuda:0').manual_seed(seed),
        controlnet_conditioning_scale=.9,guidance_scale=3.5,negative_prompt=options.get('negative_prompt',''),true_guidance_scale=1.).images[0]
    image.save(destination/'output_native.png')
    original=np.asarray(visible)
    unlocked=np.array(image.resize(visible.size,Image.Resampling.LANCZOS))
    edited=np.asarray(mask)>=128
    locked=np.where(edited[:,:,None],unlocked,original)
    Image.fromarray(locked).save(destination/'A_completed.png')
    Image.fromarray(np.dstack([locked,(locked.min(2)<245).astype(np.uint8)*255])).save(destination/'A_completed_rgba.png')
    (destination/'prompt.txt').write_text(prompt+'\n')
    save(destination/'status.json',dict(status='generated_not_reviewed',seed=seed,steps=steps,
        seconds=time.monotonic()-started,outside_ROI_changed_pixels=int(np.any(locked!=original,axis=2)[~edited].sum()),
        negative_prompt=options.get('negative_prompt',''),GT_used=False,B_used=False))
    record_mm_outputs()


def trellis(root,options):
    os.environ.update(ATTN_BACKEND='flash_attn',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    import numpy as np
    import torch
    from PIL import Image
    from trellis2 import models
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline
    from trellis2.pipelines import samplers
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    weights=Path(os.environ['AMODAL_MATE_TRELLIS_DIR'])
    configuration=read(weights/'official_pipeline.json')['args']
    mapping={'sparse_structure_decoder':'trellis1/ckpts/ss_dec_conv3d_16l8_fp16',
             'sparse_structure_flow_model':'trellis2/ckpts/ss_flow_img_dit_1_3B_64_bf16',
             'shape_slat_decoder':'trellis2/ckpts/shape_dec_next_dc_f16c32_fp16',
             'shape_slat_flow_model_512':'trellis2/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16',
             'shape_slat_flow_model_1024':'trellis2/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16'}
    loaded={name:models.from_pretrained(str(weights/relative)) for name,relative in mapping.items()}
    pipeline=Trellis2ImageTo3DPipeline(models=loaded,
        sparse_structure_sampler=getattr(samplers,configuration['sparse_structure_sampler']['name'])(**configuration['sparse_structure_sampler']['args']),
        shape_slat_sampler=getattr(samplers,configuration['shape_slat_sampler']['name'])(**configuration['shape_slat_sampler']['args']),
        sparse_structure_sampler_params=configuration['sparse_structure_sampler']['params'],
        shape_slat_sampler_params=configuration['shape_slat_sampler']['params'],
        shape_slat_normalization=configuration['shape_slat_normalization'],
        image_cond_model=DinoV3FeatureExtractor(os.environ['AMODAL_MATE_DINO_DIR']),rembg_model=None,low_vram=True)
    pipeline.cuda()
    torch.manual_seed(options.get('seed',42))
    image=Image.open(root/'outputs/mm/A_completed_rgba.png').convert('RGBA')
    crop_path=root/'inputs/trellis_crop_override.json'
    crop=read(crop_path if crop_path.exists() else root/'inputs/observation.json')['fixed_crop_xyxy']
    rgba=np.asarray(image.crop(crop)).astype(np.float32)/255
    image=Image.fromarray((rgba[:,:,:3]*rgba[:,:,3:4]*255).astype(np.uint8))
    destination=root/'outputs/G4'
    destination.mkdir(parents=True,exist_ok=False)
    image.save(destination/'model_input.png')
    from roi_tracking import record_trellis_input, bind_existing_generation
    record_trellis_input(image)
    sparse_parameters={key:options[name] for key,name in [('steps','sparse_steps'),('guidance_strength','sparse_guidance')] if name in options}
    shape_parameters={key:options[name] for key,name in [('steps','shape_steps'),('guidance_strength','shape_guidance')] if name in options}
    with torch.no_grad():
        conditioning512=pipeline.get_cond([image],512)
        conditioning1024=pipeline.get_cond([image],1024)
        coordinates=pipeline.sample_sparse_structure(conditioning512,32,1,sparse_parameters)
        latent,resolution=pipeline.sample_shape_slat_cascade(conditioning512,conditioning1024,
            pipeline.models['shape_slat_flow_model_512'],pipeline.models['shape_slat_flow_model_1024'],512,1024,coordinates,shape_parameters,49152)
        meshes,_=pipeline.decode_shape_slat(latent,resolution)
        mesh=meshes[0]
        np.savez_compressed(destination/'decoded_before_native_cleanup.npz',vertices=mesh.vertices.cpu().numpy(),faces=mesh.faces.cpu().numpy())
        mesh.fill_holes()
        np.savez_compressed(destination/'raw.npz',vertices=mesh.vertices.cpu().numpy(),faces=mesh.faces.cpu().numpy())
    save(destination/'generation.json',dict(status='generated_not_reviewed',seed=options.get('seed',42),
        cascade='512_to_1024',GT_used=False,B_used=False,input_sha256=digest(root/'outputs/mm/A_completed_rgba.png'),
        model_input_sha256=digest(destination/'model_input.png'),sparse_overrides=sparse_parameters,shape_overrides=shape_parameters))
    bind_existing_generation()
