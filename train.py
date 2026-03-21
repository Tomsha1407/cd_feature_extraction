import yaml
import torch
import torch.nn as nn
import numpy as np
import random
import os
import cv2
from pathlib import Path
from torch.utils.data import DataLoader
from dataloader.cd_dataset import CDDataset
from models import SignalReconstructor

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
g = torch.Generator()
g.manual_seed(42)

def set_seed(seed: int = 42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # For multi-GPU setups
    # makses cuDNN deterministic (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Pytorch >= 1.8: global deterministic ops flag
    # torch.use_deterministic_algorithms(True)
    cv2.setRNGSeed(seed)

def main(config_path):
    set_seed(42)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    Path(config['output_dir']).mkdir(parents=True, exist_ok=True)
    # get dataset and dataloader
    dataset_training = CDDataset(data_dir=config['data_dir'], nrx=config['nrx'], ntx=config['ntx'], nt=config['nt'], frame=config['frame'], assumed_c=config['assumed_c'])
    dataloader_training = DataLoader(dataset_training, batch_size=config['batch_size'], shuffle=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ### init model###
    model = SignalReconstructor()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    criterion = nn.MSELoss()
    ### train loop ###
    for epoch in range(config['epochs']):
        model.train()
        epoch_loss = 0
        for batch in dataloader_training:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f'Epoch {epoch+1}/{config["epochs"]}, Loss: {epoch_loss / len(dataloader_training):.4f}')


if __name__ == '__main__':
    config_path ='configs/default_config.yaml'
    main(config_path)