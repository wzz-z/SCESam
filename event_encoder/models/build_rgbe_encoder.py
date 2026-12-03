import torch
from torch import nn
import torch.nn.functional as F
from functools import partial
from  segment_anything_event.modeling import ImageEncoderViT,EvimgEncoderViT


class RGBE_Encoder(nn.Module):
    def __init__(
        self,
        image_encoder: ImageEncoderViT,
        evimg_encoder: EvimgEncoderViT,
    ) -> None:
        """
        SAM predicts object masks from an image and input prompts.
        Arguments:
          image_encoder (ImageEncoderViT): The backbone used to encode the
            image into image embeddings that allow for efficient mask prediction.
          prompt_encoder (PromptEncoder): Encodes various types of input prompts.
          mask_decoder (MaskDecoder): Predicts masks from the image embeddings
            and encoded prompts.
          pixel_mean (list(float)): Mean values for normalizing pixels in the input image.
          pixel_std (list(float)): Std values for normalizing pixels in the input image.
        """
        super().__init__()
        self.image_encoder = image_encoder
        self.evimg_encoder = evimg_encoder

    @property
    def device(self):
        return self.image_pixel_mean.device

    # @torch.no_grad()
    def forward(self,images,evimgs):
        """
        Arguments:
          batched_input (list(dict)): A list over input images, each a
            dictionary with the following keys. A prompt key can be
            excluded if it is not present.
              'image': The image as a torch tensor in 3xHxW format,
                already transformed for input to the model.

        Returns:
          (list(dict)): A list over input images, where each element is
            as dictionary with the following keys.
              'masks': (torch.Tensor) Batched binary mask predictions,
                with shape BxCxHxW, where B is the number of input prompts,
                C is determined by multimask_output, and (H, W) is the
                original size of the image.
        """
        input_images = self.image_preprocess(images)
        input_evimgs = self.evimg_preprocess(evimgs)
        image_embeddings_dict, img_high_freq = self.image_encoder(input_images)
        evimg_embeddings_dict,sparse_matrix_dict,env_high_freq = self.evimg_encoder(input_evimgs)

        return image_embeddings_dict,evimg_embeddings_dict,sparse_matrix_dict,img_high_freq,env_high_freq


    def image_preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """pad to a square input."""
        # Pad
        h, w = x.shape[-2:]
        padh = self.image_encoder.img_size - h
        padw = self.image_encoder.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def evimg_preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """pad to a square input."""
        # Pad
        h, w = x.shape[-2:]
        padh = self.evimg_encoder.img_size - h
        padw = self.evimg_encoder.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x


def _build_rgbe_encoder_b(checkpoint_path, sparse_topk=64):
        rgbe_encoder = RGBE_Encoder(image_encoder=ImageEncoderViT(
                med_feature_indexes=[2, 5, 8, 11],
                depth=12,
                embed_dim=768,
                img_size=512,
                mlp_ratio=4,
                norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
                num_heads=12,
                patch_size=16,
                qkv_bias=True,
                use_rel_pos=True,
                global_attn_indexes=[2, 5, 8, 11],
                window_size=14,
                out_chans=256),
                evimg_encoder=EvimgEncoderViT(
                med_feature_indexes=[2, 5, 8, 11],
                depth=12,
                embed_dim=768,
                img_size=512,
                mlp_ratio=4,
                norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
                num_heads=12,
                patch_size=16,
                qkv_bias=True,
                use_rel_pos=True,
                global_attn_indexes=[2, 5, 8, 11],
                window_size=14,
                sparse_topk=sparse_topk,
                out_chans=256),)

        rgbe_encoder_dict = rgbe_encoder.state_dict()
        checkpoint_path = checkpoint_path
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        for key,value in checkpoint.items():
            if "image_encoder" in key:
                new_key = key[14:]
                rgbe_encoder_dict["image_encoder." + new_key] = value
                rgbe_encoder_dict["evimg_encoder." + new_key] = value
                if "pos_embed" in new_key:
                    rgbe_encoder_dict["image_encoder." + new_key] = value[:,:32,:32,:]
                    rgbe_encoder_dict["evimg_encoder." + new_key] = value[:,:32,:32,:]
                if "rel_pos_h" in new_key or "rel_pos_w" in new_key:
                    if value.shape[0] == 127:
                        rgbe_encoder_dict["image_encoder." + new_key] = value[32:-32, :]
                        rgbe_encoder_dict["evimg_encoder." + new_key] = value[32:-32, :]
             
        rgbe_encoder.load_state_dict(rgbe_encoder_dict, strict=False)
        frozen_param_names = set()
        for key in checkpoint.keys():
            if "image_encoder" in key:
                new_key = key[14:]
                frozen_param_names.add("image_encoder." + new_key)
                frozen_param_names.add("evimg_encoder." + new_key)

        for name, param in rgbe_encoder.named_parameters():
            if name in frozen_param_names:
                param.requires_grad = False

        return rgbe_encoder


