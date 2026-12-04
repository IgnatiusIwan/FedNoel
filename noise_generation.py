import copy
import numpy as np
import random


def random_noise_generation(subjects_train_label, noisy_client_idx, num_activities, 
                            logger=None, p_noise=1.0, noise_lower_bound=0.0, noise_upper_bound = 1.0): 
    
    # select classes with noise
    possible_noisy_classes = random.sample(range(num_activities), int(p_noise * num_activities))
    
    print(f"Set of possible noisy classes: {possible_noisy_classes} ")
    if logger is not None:
        logger.info(f"Set of possible noisy classes: {possible_noisy_classes}")
    
    client_label_indicator = []
    # separate the client data following the dictionary of users data index
    client_noise_dict = { 
                            client_idx: {} for client_idx in range(len(subjects_train_label))
    }
    
    gamma_s = np.array([0.] * len(subjects_train_label))
    # assign 1 for the noisy clients
    gamma_s[noisy_client_idx] = 1.0
    gamma_c_initial = np.random.rand(len(subjects_train_label))
    gamma_c_initial = (noise_upper_bound - noise_lower_bound) * gamma_c_initial + noise_lower_bound
    noise_client_levels = gamma_s * gamma_c_initial
    
    for client_idx, y_train  in enumerate(subjects_train_label):
        # for logging
        client_noises_per_class = client_noise_dict[client_idx]
        client_label_mask = np.zeros(len(y_train))
        y_train_noisy = copy.deepcopy(y_train) 
        
        if client_idx in noisy_client_idx:
            
            noise_level = noise_client_levels[client_idx]
            number_of_noisy_data = int(noise_level * len(y_train))
            
            # get index from train_noisy where the class is equal to class_idx
            condition = np.isin(y_train, possible_noisy_classes)
            possible_data_indexes = np.where(condition)[0]
            
            if number_of_noisy_data > len(possible_data_indexes):
                number_of_noisy_data = len(possible_data_indexes)
            
            # sample noisy data
            noisy_data_idx = np.random.choice(possible_data_indexes, size=number_of_noisy_data)
            
            # introduce noise to the data
            for j in noisy_data_idx:
                # choose a nosiy label
                y_train_noisy[j] = np.random.choice(range(num_activities))
            
            # change mask to 1 for noisy label
            client_label_mask = np.where(y_train_noisy != y_train, 1, 0)
        
        overall_noise_ratio = np.mean(y_train_noisy != y_train)
            
        # calculate nosie ratio per class 
        for i in range(num_activities):
            location_class_indexes = np.where(y_train == i)[0]
            noise_ratio_class = np.mean(y_train_noisy[location_class_indexes] != y_train[location_class_indexes])
            # if nan, set to 0
            noise_ratio_class = 0.0 if np.isnan(noise_ratio_class) else noise_ratio_class
            client_noises_per_class[i] = round(noise_ratio_class, 3)
            
            print(f"Client {client_idx} class {i} number of data: {len(location_class_indexes)}")
            if logger is not None:
                logger.info(f"Client {client_idx} class {i} number of data: {len(location_class_indexes)}")
        
        # assign the new noisy label to the client
        subjects_train_label[client_idx] = y_train_noisy
        
        client_label_indicator.append(client_label_mask)
        
        print("Client %d label %d, noise level: %.4f (%.4f), real noise ratio: %.4f" % (
            client_idx, i, noise_client_levels[client_idx], noise_client_levels[client_idx] * 0.9, overall_noise_ratio))
        
        if logger is not None:
            logger.info("Client %d label %d, noise level: %.4f (%.4f), real noise ratio: %.4f" % (
                client_idx, i, noise_client_levels[client_idx], noise_client_levels[client_idx] * 0.9, overall_noise_ratio))
        
        print(f"Client {client_idx} noise level: {client_noises_per_class}")
        if logger is not None:
            logger.info(f"Client {client_idx} noise level: {client_noises_per_class}")
            logger.info("-" * 20)
    
    return subjects_train_label, client_label_indicator , client_noise_dict
