import torch
import yaml
from models import SignalReconstructor
from dataloader.cd_dataset import CDDataset

def test_reconstruction():
    with open('configs/default_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    dataset = CDDataset(data_dir=config['data_dir'], nrx=config['nrx'], ntx=config['ntx'], nt=config['nt'], frame=config['frame'], assumed_c=config['assumed_c'])
    sample = dataset[0]
    model = SignalReconstructor()
    output = model(sample.unsqueeze(0))  # add batch dim
    print(f'Input shape: {sample.shape}')
    print(f'Output shape: {output.shape}')
    assert output.shape == sample.shape, f"Shape mismatch: {output.shape} vs {sample.shape}"
    loss = torch.nn.MSELoss()(output, sample.unsqueeze(0))
    print(f'Reconstruction loss: {loss.item():.4f}')
    features = model.get_encoder_features(sample.unsqueeze(0))
    print(f'Feature shapes: {[f.shape for f in features]}')
    print("Test passed!")

if __name__ == '__main__':
    test_reconstruction()
