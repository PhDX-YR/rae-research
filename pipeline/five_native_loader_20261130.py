"""Reuse the matching full native systems; redirect only offline resource paths."""
import dataclasses
import hashlib
import math
import os
from pathlib import Path
import sys

BASE=Path('E:/XYR-RAE')
DINO=Path('D:/noiseprints-fuxian/analysis/rae_native/RAE')
BENCH=BASE/'runtime/diffusion-bench'
MODELS=BASE/'models'
SPEC={
 'siglip2':dict(shape=(768,16,16),resolution=256,slot=0),
 'pe':dict(shape=(1024,16,16),resolution=256,slot=1),
 'dinov2_512':dict(shape=(768,32,32),resolution=512,slot=2),
 'dinov2_ag256':dict(shape=(768,16,16),resolution=256,slot=3)}

def load(system,torch):
    # Memory-mapCPU checkpoint storage, preserving tensors and strict native loading.
    original_load=torch.load
    def mapped(path,*args,**kwargs):
        kwargs.setdefault('map_location','cpu');kwargs.setdefault('mmap',True)
        kwargs.setdefault('weights_only',False)
        return original_load(path,*args,**kwargs)
    torch.load=mapped
    if system in ('siglip2','pe'):
        os.chdir(BENCH);sys.path.insert(0,str(BENCH/'src'))
        from omegaconf import OmegaConf
        from configs.stage2 import Stage2Config
        from stage2.transport import create_transport,create_sampler
        from utils.guidance_utils import get_model_forward_fn
        from utils.model_utils import instantiate_from_config
        if system=='siglip2':
            from transformers import SiglipVisionModel
            old=SiglipVisionModel.from_pretrained.__func__
            def offline(cls,path,*args,**kwargs):
                assert path=='google/siglip2-base-patch16-256'
                kwargs['local_files_only']=True
                return old(cls,str(MODELS/'siglip2/encoder'),*args,**kwargs)
            SiglipVisionModel.from_pretrained=classmethod(offline)
        else:
            from encoders.models import pe
            def offline_pe(name,checkpoint_path=None):
                assert name=='PE-Core-L14-336'
                return str(MODELS/'pe/PE-Core-L14-336.pt')
            pe.fetch_pe_checkpoint=offline_pe
        config=BENCH/f'configs/stage2/sampling/imagenet/ddt-en28d1152hd72-dn2d2048hd128-rae-{ "siglip2-vit-b" if system=="siglip2" else "pe-vit-l" }-vpred-t4c8.yaml'
        cfg=OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Stage2Config),OmegaConf.load(config)))
        cfg.post_process()
        folder=MODELS/system
        cfg.stage_1.params['pretrained_decoder_path']=str(folder/'decoder.pt')
        cfg.stage_1.params['normalization_stat_path']=str(folder/'stats.pt')
        cfg.stage_2.ckpt=str(folder/('stage2_full.pt' if system=='siglip2' else 'stage2_ema.pt'))
        cfg.prepare_model_params();cfg.sampler.num_steps=50
        assert not cfg.guidance.any_guidance_active
        rae=instantiate_from_config(cfg.stage_1).cuda().eval()
        decoder_path=folder/'decoder.pt'
        model=instantiate_from_config(cfg.stage_2).cuda().eval()
        fn,kwargs=get_model_forward_fn(model,cfg.guidance)
        shift=math.sqrt(cfg.misc.time_dist_shift_dim/cfg.misc.time_dist_shift_base)
        transport=create_transport(cfg.transport,time_dist_shift=shift,time_dist_shift_eval=shift)
        sampler=create_sampler(transport,cfg.guidance).sample_ode(**dataclasses.asdict(cfg.sampler))
        def sample(eps,label):return sampler(eps,fn,context=label,attn_mask=None,**kwargs)[-1]
        shape=tuple(cfg.misc.latent_size)
    else:
        os.chdir(DINO);sys.path.insert(0,str(DINO/'src'))
        from utils.train_utils import parse_configs
        from utils.model_utils import instantiate_from_config
        from stage2.transport import create_transport,Sampler
        name='ImageNet512/DiTDH-XL_DINOv2-B_decXL_AG.yaml' if system=='dinov2_512' else 'ImageNet256/DiTDHXL-DINOv2-B_AG.yaml'
        config=DINO/'configs/stage2/sampling'/name
        rae_cfg,model_cfg,tr,sm,guide,misc,_,_=parse_configs(str(config))
        rae_cfg.params.encoder_config_path=str(DINO/'hf_encoder')
        rae_cfg.params.encoder_params.dinov2_path=str(DINO/'hf_encoder')
        expansion=MODELS/'expansion'
        if system=='dinov2_512':
            rae_cfg.params.pretrained_decoder_path=str(expansion/'decoders/dinov2/wReg_base/ViTXL_n08_i512/model.pt')
            rae_cfg.params.normalization_stat_path=str(expansion/'stats/dinov2/wReg_base/imagenet1k_512/stat.pt')
            model_cfg.ckpt=str(expansion/'DiTs/Dinov2/wReg_base/ImageNet512/DiTDH-XL_ep400/stage2_model.pt')
            guide.guidance_model.ckpt=str(expansion/'DiTs/Dinov2/wReg_base/ImageNet512/DiTDH-S_ep20/stage2_model.pt')
            scale=1.5
        else:
            guide.guidance_model.ckpt=str(expansion/'DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-S_ep14/stage2_model.pt')
            scale=1.42
        assert guide.method=='autoguidance' and guide.scale==scale and sm.params.num_steps==50
        rae=instantiate_from_config(rae_cfg).cuda().eval()
        decoder_path=Path(rae_cfg.params.pretrained_decoder_path)
        model=instantiate_from_config(model_cfg).cuda().eval()
        extra=instantiate_from_config(guide.guidance_model).cuda().eval()
        shift=math.sqrt(misc.time_dist_shift_dim/misc.time_dist_shift_base)
        transport=create_transport(**tr.params,time_dist_shift=shift)
        sampler=Sampler(transport).sample_ode(**sm.params)
        lo=guide.get('t_min',0.0);hi=guide.get('t_max',1.0)
        def sample(eps,label):
            z=torch.cat([eps,eps],0);y=torch.cat([label,torch.full_like(label,1000)],0)
            return sampler(z,model.forward_with_autoguidance,y=y,cfg_scale=scale,cfg_interval=(lo,hi),additional_model_forward=extra.forward)[-1].chunk(2,dim=0)[0]
        shape=tuple(misc.latent_size)
    assert shape==SPEC[system]['shape']
    # HuggingFace legitimately loads one parameter at a time withstrict=False.
    # Validate the complete decoder separately instead of overriding that API.
    decoder_state=torch.load(decoder_path,map_location='cpu',weights_only=True,mmap=True)
    assert set(decoder_state)==set(rae.decoder.state_dict()),'Complete decoder keys mismatch'
    assert all(decoder_state[k].shape==v.shape for k,v in rae.decoder.state_dict().items()),'Decoder shape mismatch'
    del decoder_state
    return rae,sample,dict(system=system,shape=shape,config_path=str(config),config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            loader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),native_steps=50,complete_decoder_keys_shapes_verified=True,
            torch=torch.__version__,runtime_root=str(BENCH if system in ('siglip2','pe') else DINO))
