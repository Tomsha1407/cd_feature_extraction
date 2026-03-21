import h5py

raw_path = (f"{DATA_DIR}/{exp_name}.raw")
    raw_data = extract_image_data(raw_path)

    # Get IQ data, time zeros, sampling and demodulation frequency, and element positions

    # path_data = os.path.join( DATA_DIR, exp_name )
    path_data = (f"{DATA_DIR}/{exp_name}.ush5")
    with h5py.File(path_data, 'r') as f:
        print("Root keys:", list(f.keys()))
        fs = float(f["afe"][f"[{frame}]"]["sampling_rate_IQ"][0])
        # fd = float(f["afe"][f"[{frame}]"]["demod_frequency"]['f_demod'][0,0])
        fd = np.array(f["afe/[0]/demod_frequency"]['f_demod'])
        t0 = (np.array(f['channel_data'][f"[{frame}]"]['first_patient_sample'])[0]/fs) 
        tx_origin = np.array(f["tx_setup"][f"[{frame}]"]["origin"]).T  # Shape: (3, 204) - effective TX sources
        elemnt_position = np.array(f["probe/element_positions"]).T  # Shape: (3, 238) - RX elements
        rx_origin = np.array(f["rx_geometry"][f"[{frame}]"]["origin"]).T #(3, 816)
        tx_direction = np.array(f["tx_setup"][f"[{frame}]"]["direction"]) #(204,3)   
        print("here")
        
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
    iqdata_full = element_data_from_CD[frame] #(204,238,1104) =(tx,rx,nt)
    iqdata_full = iqdata_full.transpose(1,0,2) #(rx,tx,nt)
    # Remove rx padding symmetrically from center:
    num_elemnts = elemnt_position.shape[1]
    remove_rx = (iqdata_full.shape[0] - num_elemnts) // 2
    iqdata = iqdata_full[remove_rx:iqdata_full.shape[0]-remove_rx,:, :]

    if ntx != None:
        keep_tx = (iqdata.shape[1] - ntx) //2    
        iqdata = iqdata[:,keep_tx:keep_tx+ntx, :]
        tx_origin = tx_origin[:,keep_tx:keep_tx+ntx]
        tx_direction = tx_direction[keep_tx:keep_tx+ntx,:]
    if nrx != None:
        keep_rx = (iqdata.shape[0] - nrx) //2    
        iqdata = iqdata[keep_rx:keep_rx+nrx,:, :]
        elemnt_position = elemnt_position[:, keep_rx:keep_rx+nrx]

    if nt != None:
        iqdata = iqdata[:,:,:nt]
        fd = fd[:,:nt]

    del tmp_ch_data
    del iqdata_full
    del ch_data
    del data
    del channel_data_list
    del element_data_from_CD

    # xe, _, ze = jnp.array(elemnt_position)
    xe, _, ze = jnp.array(tx_origin)
    ## rx elemnt position
    r_xe, _, r_ze = jnp.array(elemnt_position)
    wl0 = ASSUMED_C / fd[0,0]  # wavelength (λ)

    BMODE_X_MIN = -(iqdata.shape[1]*wl0)/(6)
    BMODE_X_MAX = (iqdata.shape[1]*wl0)/(6)
    BMODE_Z_MIN = -(iqdata.shape[2]*wl0)/(6)
    BMODE_Z_MAX = (iqdata.shape[2]*wl0)/(6)