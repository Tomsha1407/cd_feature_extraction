from torch.utils.data import Dataset
from dataloader.data_utils import channel_to_element
import h5py
import os
import numpy as np
import torch

class CDDataset(Dataset):
    def __init__(self, data_dir, nrx=None, ntx=None, nt=None, frame=0,assumed_c=1540):
        self.data_dir = data_dir
        self.nrx = nrx
        self.ntx = ntx
        self.nt = nt
        self.frame = frame
        self.assumed_c = assumed_c
        self.data = os.listdir(data_dir)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        file = self.data[idx]
        with h5py.File(os.path.join(self.data_dir, file), 'r') as f:
            fs = float(f["afe"][f"[{self.frame}]"]["sampling_rate_IQ"][0])
            # fd = float(f["afe"][f"[{self.frame}]"]["demod_frequency"]['f_demod'][0,0])
            fd = np.array(f["afe/[0]/demod_frequency"]['f_demod'])
            self.wl0 = self.assumed_c / fd[0 ,0]  # wavelength (λ)
            t0 = (np.array(f['channel_data'][f"[{self.frame}]"]['first_patient_sample'])[0]/fs) 
            tx_origin = np.array(f["tx_setup"][f"[{self.frame}]"]["origin"]).T  # Shape: (3, 204) - effective TX sources
            elemnt_position = np.array(f["probe/element_positions"]).T  # Shape: (3, 238) - RX elements
            rx_origin = np.array(f["rx_geometry"][f"[{self.frame}]"]["origin"]).T #(3, 816)
            tx_direction = np.array(f["tx_setup"][f"[{self.frame}]"]["direction"]) #(204,3)   
            data = {}
            channel_data_list = []
            num_streams =6
            for i in range(num_streams):
                try:
                    tmp_ch_data = f["hidden_data"]["channel_data"][f"[{i}]"]["channel_data_int16"]
                except KeyError:
                    tmp_ch_data = f["hidden_data"]["channel_data"]["[0]"]["channel_data_int16"]
                ch_data = np.concatenate([
                    np.expand_dims(np.array(tmp_ch_data[:, :, :]['i'], dtype=np.int16), axis=-1),
                    np.expand_dims(np.array(tmp_ch_data[:, :, :]['r'], dtype=np.int16), axis=-1)
                ], axis=3)
                channel_data_list.append(ch_data)
            data["channel_data"] = np.stack(channel_data_list, axis=0)
            data["channel_element_mapping"] = np.stack([
                np.array(f["channel_data"][f"[{i}]"]["channel_element_map"]) for i in range(num_streams)
            ], axis=0)
        # change iqdata to elment_data. i.e arrange the cd correctly 

        element_data_from_CD = channel_to_element(channel_data=data["channel_data"], ch2el=data["channel_element_mapping"])
        iqdata_full = element_data_from_CD[self.frame] #(204,238,1104) =(tx,rx,nt)
        iqdata_full = iqdata_full.transpose(1,0,2) #(rx,tx,nt)
        # Remove rx padding symmetrically from center:
        num_elemnts = elemnt_position.shape[1]
        remove_rx = (iqdata_full.shape[0] - num_elemnts) // 2
        iqdata = iqdata_full[remove_rx:iqdata_full.shape[0]-remove_rx,:, :]

        if self.ntx != None:
            keep_tx = (iqdata.shape[1] - self.ntx) //2    
            iqdata = iqdata[:,keep_tx:keep_tx+self.ntx, :]
            tx_origin = tx_origin[:,keep_tx:keep_tx+self.ntx]
            tx_direction = tx_direction[keep_tx:keep_tx+self.ntx,:]
        if self.nrx != None:
            keep_rx = (iqdata.shape[0] - self.nrx) //2    
            iqdata = iqdata[keep_rx:keep_rx+self.nrx,:, :]
            elemnt_position = elemnt_position[:, keep_rx:keep_rx+self.nrx]

        if self.nt != None:
            iqdata = iqdata[:,:,:self.nt]
            fd = fd[:,:self.nt]
        # # Transpose to (tx, rx, nt)
        # iqdata = iqdata.transpose(1, 0, 2)
        # # Convert to real/imag channels
        # real_part = iqdata.real.astype(np.float32)
        # imag_part = iqdata.imag.astype(np.float32)
        # data_tensor = torch.stack([torch.tensor(real_part), torch.tensor(imag_part)], dim=0)
        # # Normalize per sample
        # data_tensor = (data_tensor - data_tensor.mean(dim=[1,2,3], keepdim=True)) / (data_tensor.std(dim=[1,2,3], keepdim=True) + 1e-8)
        # del tmp_ch_data
        del iqdata_full
        del ch_data
        del data
        del channel_data_list
        del element_data_from_CD
        # return data_tensor
        return self.data[idx]


# def custom_collate(batch): # for custom preprocessing of batch data if needed
#     # Separate the input features and labels
#     inputs = [item[0] for item in batch]
#     labels = [item[1] for item in batch]

#     # Pad sequences to the same length (if input features are sequences)
#     inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=0)

#     return inputs_padded, torch.tensor(labels)
