import os
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from event_encoder.loss.loss_function import TotalLoss
from event_encoder.data_utlis.data_loader import RGBEData
from event_encoder.models.build_rgbe_encoder import _build_rgbe_encoder_b

@dataclass
class Config:
    cuda_devices: str = '0,1,2,3'
    dataset_dir: str = '/datasets/train'
    checkpoint_path: str = '/pretrained/sam_vit_b.pth'
    save_dir: str = '/experiences'
    batch_size: int = 32
    num_workers: int = 32
    prefetch_factor: int = 2
    pin_memory: bool = True
    epochs: int = 5
    learning_rate: float = 1e-3
    lr_gamma: float = 0.9
    lr_step_epoch: int = 3
    block_feature_indexes: list = field(default_factory=lambda: [2, 5, 8, 11])
    block_loss_weight: list = field(default_factory=lambda: [0.1, 0.4, 0.7, 1.0])
    sparse_topk: int = 64
    print_interval: int = 100
    save_interval: int = 200

def run(cfg: Config):
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.cuda_devices
    print('='*40 + ' Training script for event_vit_encoder ' + '='*40)
    
    RGBEDataset = RGBEData(cfg.dataset_dir)
    RGBELoader = torch.utils.data.DataLoader(
        dataset=RGBEDataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        prefetch_factor=cfg.prefetch_factor
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    RGBE_Encoder = _build_rgbe_encoder_b(cfg.checkpoint_path, sparse_topk=cfg.sparse_topk).to(device)
    RGBE_Encoder = nn.DataParallel(RGBE_Encoder)

    train_para_name_list = [name for name, param in RGBE_Encoder.module.named_parameters() if param.requires_grad]
    print("Train Params:", train_para_name_list)
    
    trainable_params = [{'params': [p for name, p in RGBE_Encoder.module.named_parameters() if name in train_para_name_list]}]
    optimizer = torch.optim.Adam(params=trainable_params, lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=cfg.lr_gamma)
    
    loss_fun = TotalLoss(
        block_feature_indexes=cfg.block_feature_indexes, 
        block_loss_weight=cfg.block_loss_weight
    ).to(device)

    iteration = 0
    os.makedirs(cfg.save_dir, exist_ok=True)
    RGBE_Encoder.train()

    for epoch in range(cfg.epochs):
        print(f'\n======================================== epoch {epoch} ========================================')

        log_loss_sum = 0.0
        log_source_loss_sum = [0.0] * 5
        log_loss_sum_list = [0.0] * 5
        epoch_loss_sum = 0.0
        epoch_steps = 0
        
        for images, evimgs in RGBELoader:
            images, evimgs = images.to(device), evimgs.to(device)

            optimizer.zero_grad()

            image_embeddings_dict, evimg_embeddings_dict, sparse_matrix_dict, img_high_freq, env_high_freq = RGBE_Encoder(images, evimgs)

            loss, source_loss_list, loss_list = loss_fun(
                image_embeddings_dict, evimg_embeddings_dict, sparse_matrix_dict, img_high_freq, env_high_freq
            )
            
            total_loss = loss
            
            total_loss.backward()
            optimizer.step()
            
            val_loss = total_loss.item()
            log_loss_sum += val_loss
            epoch_loss_sum += val_loss
            
            log_source_loss_sum = [x + y.item() for x, y in zip(log_source_loss_sum, source_loss_list)]
            log_loss_sum_list = [x + y.item() for x, y in zip(log_loss_sum_list, loss_list)]

            iteration += 1
            epoch_steps += 1

            if iteration % cfg.print_interval == 0:
                avg_loss = log_loss_sum / cfg.print_interval
                avg_source = [round(x / cfg.print_interval, 4) for x in log_source_loss_sum]
                avg_loss_list = [round(x / cfg.print_interval, 4) for x in log_loss_sum_list]
                
                print(f'Iteration: {iteration:05d} | Loss: {avg_loss:.4f} | Source Loss: {avg_source} | Loss List: {avg_loss_list}')
                
                log_loss_sum = 0.0
                log_source_loss_sum = [0.0] * 5
                log_loss_sum_list = [0.0] * 5
                
            if iteration % cfg.save_interval == 0:
                save_path = os.path.join(cfg.save_dir, f'rgbe_encoder_{(iteration // cfg.save_interval):03d}_iter.pth')
                torch.save(RGBE_Encoder.module.state_dict(), save_path)
                print(f"--> [Saved Checkpoint]: {save_path}")
                
        if epoch % cfg.lr_step_epoch == 0 and epoch != 0:
            scheduler.step()
            print(f"--> Learning rate decayed. Current LR: {scheduler.get_last_lr()[0]:.6f}")
            
        if epoch_steps > 0:
            print(f'Epoch {epoch} finished. Total Iterations: {iteration} | Epoch Avg Loss: {(epoch_loss_sum / epoch_steps):.4f}')


if __name__ == '__main__':
    config = Config()
    run(config)
