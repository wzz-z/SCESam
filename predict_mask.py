import os
from glob import glob
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_evimg_model_registry,SamAutomaticMaskGenerator
from segment_anything.utils.mask_postprocess import *

device = "cuda"

encoder_checkpoint ="/rgbe_encoder_053_iter.pth"
decoder_checkpoint ="/pretrained/sam_vit_b.pth"
model_type = "vit_b"

sam = sam_evimg_model_registry[model_type](input_signal="evimg",
                                           encoder_checkpoint=encoder_checkpoint,
                                           decoder_checkpoint=decoder_checkpoint)
sam.to(device=device)
mask_generator = SamAutomaticMaskGenerator(sam,
                                           points_per_side=64,
                                           pred_iou_thresh=0.65,
                                           stability_score_thresh=0.8,
                                           crop_nms_thresh= 0.6,
                                           min_mask_region_area=400,
                                           output_mode = "binary_mask",)

evimg_path = "/0488.jpg"
save_path = "/output.png"
evimg = cv2.imread(evimg_path)
evimg = cv2.cvtColor(evimg, cv2.COLOR_BGR2RGB)
masks = mask_generator.generate(evimg)
masks = remove_small_mask(masks)
masks = remove_repeat_mask(masks)
mask_image = obtain_mask_image(masks) * 255
mask_image = mask_image.astype(np.uint8)
cv2.imwrite(save_path, mask_image)

