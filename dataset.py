import os
import pandas as pd
import numpy as np
import logging
import scipy.io as sio
from sklearn.model_selection import train_test_split

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

def calc_amplitude(data):
    # data: (sensor, length)
    return np.sqrt(np.array(np.power(data[0,:], 2) + np.power(data[1,:], 2) + np.power(data[2,:],2),dtype='float'))


def load_usc_had(dir='dataset/USC-HAD',
                 seq_length=50,
                 included_class= None,
                 include_amplitude=False,
                 second=3,
                 overlap_rate=0.0):
    # subjects
    users = np.array(list(range(1,15)))
    
    # activities name
    activities_name = ['Walking Forward', 'Walking Left', 'Walking Right', 'Walking Upstairs', 'Walking Downstairs',
                          'Running Forward', 'Jumping Up', 'Sitting', 'Standing', 'Sleeping', 'Elevator Up', 'Elevator Down']
    
    if included_class is not None:
        activities = included_class
    else:
        activities = range(1, 13)
    
    reassign= { class_name : i for i, class_name in enumerate(activities)}
    # subjects_dataset
    subject_features = []
    subject_labels = []
    subject_activities = [activities_name[activity-1] for activity in activities]
    freq_scaling = 100 // seq_length
    
    window_length = int(seq_length*second)
    overlap = 1.0 - overlap_rate
    stride = int(window_length * overlap)
    
    for subject in users:
        subject_data = []
        subject_label = []
        for activity in activities:
            for trial in range(1, 6):
                data = sio.loadmat("%s/Subject%d%sa%dt%d.mat" % (dir, subject, os.sep, activity, trial))
                data = np.array(data['sensor_readings'])[::freq_scaling]
                for i in range(0, data.shape[0] - window_length + 1, stride): 
                    i1 = i
                    i2 = i + window_length
                    
                    label = reassign[activity]
                    
                    acc = data[i1:i2, 0:3].T
                    gyro = data[i1:i2, 3:6].T
                    
                    if include_amplitude:
                        acc_amplitude = calc_amplitude(acc)
                        gyro_amplitude = calc_amplitude(gyro)
                        acc_gyr = np.vstack((acc, acc_amplitude, gyro, gyro_amplitude))
                    else:
                        acc_gyr = np.vstack((acc, gyro))
                        
                    # if there are NaN value , replace with mean of the window
                    mean_without_nan = np.nanmean(acc_gyr, axis=1)
                    # replace missing value in each row with mean
                    acc_gyr = np.where(np.isnan(acc_gyr), mean_without_nan[:, np.newaxis], acc_gyr)
                    
                    subject_data.append(acc_gyr)
                    subject_label.append(label)
                    
        # save the subject dataset
        subject_features.append(np.array(subject_data))
        subject_labels.append(np.array(subject_label))
        print(f"data shape: {np.array(subject_data).shape, np.array(subject_label).shape}")
        logging.info(f"data shape: {np.array(subject_data).shape, np.array(subject_label).shape}")
    
    return subject_features, subject_labels, subject_activities

    
def load_harbox(dir='dataset/large_scale_HARBox/large_scale_HARBox/'):
    # acc, gyro, mag
    
    feat_dim = 900
    n_users = 120
    class_set = ['Call','Hop','typing','Walk','Wave']
    
    # subjects_dataset
    subject_features = []
    subject_label = []
    
    for user_id in range( 1,n_users+1):    
        print(F'==> {user_id} user_id is processing data..')
        feat_client = []
        feat_label = []
        for class_id in range(len(class_set)):
            read_path = dir  +  str(user_id) + '/' + str(class_set[class_id]) + '_train' + '.txt'
            print(read_path)
            if os.path.exists(read_path):

                temp_original_data = np.loadtxt(read_path)
                temp_reshape = temp_original_data.reshape(-1, 100, 10)
                temp_coll = temp_reshape[:, :, 1:10].reshape(-1, feat_dim)
                temp_coll = temp_coll.reshape(-1,feat_dim//9,9)
                # permute to (sensor, length)
                temp_coll = temp_coll.transpose(0,2,1)
                count_img = temp_coll.shape[0]
                temp_label = class_id * np.ones(count_img)

                feat_client.extend(temp_coll)
                feat_label.extend(temp_label)
            # print(temp_coll.shape )
        print(np.array(feat_client).shape)
        
        subject_features.append(np.array(feat_client))
        subject_label.append(np.array(feat_label, dtype='long'))
    
    return subject_features, subject_label, class_set

def load_pamap2(dir='dataset/PAMAP2/PAMAP2_Dataset/Protocol',
                seq_length=100,
                included_class= None,
                include_amplitude=False,
                second=2,
                overlap_rate=0.0,
                get_label='avg'):
    
    def generate_three_IMU(name):
        x = name +'_x'
        y = name +'_y'
        z = name +'_z'
        return [x,y,z]

    def generate_four_IMU(name):
        x = name +'_x'
        y = name +'_y'
        z = name +'_z'
        w = name +'_w'
        return [x,y,z,w]

    def generate_cols_IMU(name):
        # temp
        temp = name+'_temperature'
        output = [temp]
        # acceleration 16
        acceleration16 = name+'_3D_acceleration_16'
        acceleration16 = generate_three_IMU(acceleration16)
        output.extend(acceleration16)
        # acceleration 6
        acceleration6 = name+'_3D_acceleration_6'
        acceleration6 = generate_three_IMU(acceleration6)
        output.extend(acceleration6)
        # gyroscope
        gyroscope = name+'_3D_gyroscope'
        gyroscope = generate_three_IMU(gyroscope)
        output.extend(gyroscope)
        # magnometer
        magnometer = name+'_3D_magnetometer'
        magnometer = generate_three_IMU(magnometer)
        output.extend(magnometer)
        # oreintation
        oreintation = name+'_4D_orientation'
        oreintation = generate_four_IMU(oreintation)
        output.extend(oreintation)
        return output

    def load_IMU():
        output = ['time_stamp','activity_id', 'heart_rate']
        hand = 'hand'
        hand = generate_cols_IMU(hand)
        output.extend(hand)
        chest = 'chest'
        chest = generate_cols_IMU(chest)
        output.extend(chest)
        ankle = 'ankle'
        ankle = generate_cols_IMU(ankle)
        output.extend(ankle)
        return output
    
    if included_class is not None:
        activities = included_class 
    else:
        activities = [1,2,3,4,5,6,7,9,10,11,12,13,16,17,18,19,20,24]
    
    # convention from pamap2
    activities_name = {
        0: 'transient',
        1: 'lying',
        2: 'sitting',
        3: 'standing',
        4: 'walking',
        5: 'running',
        6: 'cycling',
        7: 'Nordic_walking',
        9: 'watching_TV',
        10: 'computer_work',
        11: 'car driving',
        12: 'ascending_stairs',
        13: 'descending_stairs',
        16: 'vacuum_cleaning',
        17: 'ironing',
        18: 'folding_laundry',
        19: 'house_cleaning',
        20: 'playing_soccer',
        24: 'rope_jumping'
    }
        
    output = []
    cols = load_IMU()
    
    # subjects_dataset
    subject_features = []
    subject_label = []
        
    for i in range(101,110):
        path = dir + '/subject'+str(i) +'.dat'
        subject = pd.read_table(path, header=None, sep='\s+')
        subject.columns = cols 
        subject['id'] = i
        output.append(subject)

    output = pd.concat(output, ignore_index=True)
    output.reset_index(drop=True, inplace=True)
    
    # sort by timestamp and subject
    output = output.sort_values(by=['id','time_stamp'])
    
    # FIll Nan
    for colName in output.columns:
        output[colName] = output[colName].fillna(output[colName].mean())
    
    # include activites listed in activities
    output = output[output['activity_id'].isin(activities)]
    selected_activities_name = [activities_name[act] for act in activities]
    reindexing = {act: i for i, act in enumerate(activities)}
    # apply reindexing to pandas
    output['activity_id'] = output['activity_id'].apply(lambda x: reindexing[x])
    
    # delete timestamp, heart_rate, temperature, and orientation
    output.drop(columns=['time_stamp','heart_rate'], inplace=True)
    output.drop(columns=['hand_temperature','chest_temperature','ankle_temperature'], inplace=True)
    output.drop(columns=['hand_3D_acceleration_16_x', 'hand_3D_acceleration_16_y', 'hand_3D_acceleration_16_z',
                         'chest_3D_acceleration_16_x', 'chest_3D_acceleration_16_y', 'chest_3D_acceleration_16_z',
                         'ankle_3D_acceleration_16_x', 'ankle_3D_acceleration_16_y', 'ankle_3D_acceleration_16_z'], inplace=True)
    # drop magnetometer
    output.drop(columns=['hand_3D_magnetometer_x', 'hand_3D_magnetometer_y', 'hand_3D_magnetometer_z',
                         'chest_3D_magnetometer_x', 'chest_3D_magnetometer_y', 'chest_3D_magnetometer_z',
                         'ankle_3D_magnetometer_x', 'ankle_3D_magnetometer_y', 'ankle_3D_magnetometer_z'], inplace=True)
    output.drop(columns=['hand_4D_orientation_x','hand_4D_orientation_y','hand_4D_orientation_z','hand_4D_orientation_w',
                         'chest_4D_orientation_x','chest_4D_orientation_y','chest_4D_orientation_z','chest_4D_orientation_w',
                         'ankle_4D_orientation_x','ankle_4D_orientation_y','ankle_4D_orientation_z','ankle_4D_orientation_w'], inplace=True)
    
    # generate x and y for each unique subject
    subjects = output['id'].unique()
    
    window_length=int(seq_length*second)
    overlap = 1.0 - overlap_rate
    stride = int(window_length * overlap)
    
    for subject in subjects:
        subject_data = output[output['id'] == subject]
        subject_data.drop(columns=['id'], inplace=True)
        
        file_label = subject_data['activity_id']
        subject_data.drop(columns=['activity_id'], inplace=True)
        
        subject_data = subject_data.to_numpy()    
        
        features = []
        labels = []
        
        for i in range(0, subject_data.shape[0] - window_length + 1, stride):
            i1 = i
            i2 = i + window_length
            
            acc_gyro = subject_data[i1:i2].T
            # if there are NaN value , replace with mean of the window
            mean_without_nan = np.nanmean(acc_gyro, axis=1)
            # replace missing value in each row with mean
            acc_gyro = np.where(np.isnan(acc_gyro), mean_without_nan[:, np.newaxis], acc_gyro)
            
            
            if include_amplitude:
                x = []
                # calculate amplitude for every 3 columns
                length_columns = acc_gyro.shape[0]
                for i in range(0, length_columns, 3):
                    current_sensor = subject_data.iloc[:, i:i+3]
                    amplitude = calc_amplitude(current_sensor)
                    sensor_amplitude = np.vstack((current_sensor,amplitude))
                    x.append(sensor_amplitude)
                # stack 
                x = np.vstack(x)
            else:
                x = acc_gyro
            
            if get_label == 'last':
                label = file_label.iloc[i2-1]
            elif get_label == 'avg':
                label = np.argmax(np.bincount(file_label[i1:i2]))
            
            features.append(x)
            labels.append(label)
        
        subject_features.append(np.array(features))
        subject_label.append(np.array(labels))
        print(f"data shape: {np.array(features).shape, np.array(labels).shape}")
        logging.info(f"data shape: {np.array(features).shape, np.array(labels).shape}")
        
    return subject_features, subject_label, selected_activities_name

def partition_data(feature_data, feature_label, test_size, 
                    server_data_per = 0.0, unlabeled_size=0.0, logger=None):
    
    subjects_train_feature, subjects_test_feature = [], []
    subjects_train_label, subjects_test_label = [], []
    for index, subject_data in enumerate(feature_data):
        try:
            X_train, X_test, y_train, y_test= train_test_split(subject_data, feature_label[index],test_size=test_size, stratify=feature_label[index])
        except ValueError:
            X_train, X_test, y_train, y_test= train_test_split(subject_data, feature_label[index],test_size=test_size)

        subjects_train_feature.append(X_train)
        subjects_train_label.append(y_train)
        subjects_test_feature.append(X_test)
        subjects_test_label.append(y_test)
    
        print("Test data shape: ", X_test.shape, y_test.shape)
        if logger is not None:
            logger.info(f"Test data shape: {X_test.shape, y_test.shape}")
    
    # server eval data, combing client eval data into one
    global_X_test = np.concatenate(subjects_test_feature, axis=0)
    global_y_test = np.concatenate(subjects_test_label, axis=0)
    
    # if server has auxilary data
    server_aux_data = []
    server_aux_label = []
    if server_data_per > 0:

        for index, subject_data in enumerate(subjects_train_feature):
            try:
                X_train, X_test, y_train, y_test= train_test_split(subject_data, subjects_train_label[index],test_size=server_data_per, stratify=subjects_train_label[index])
            except ValueError:
                X_train, X_test, y_train, y_test= train_test_split(subject_data, subjects_train_label[index],test_size=server_data_per)
        
            subjects_train_feature[index] = X_train
            subjects_train_label[index] = y_train
            server_aux_data.append(X_test)
            server_aux_label.append(y_test)
        
        server_aux_data = np.concatenate(server_aux_data, axis=0)
        server_aux_label = np.concatenate(server_aux_label, axis=0)
        
        print("Server auxilary data shape: ", server_aux_data.shape, server_aux_label.shape)
        if logger is not None:
            logger.info(f"Server auxilary  shape: {server_aux_data.shape, server_aux_label.shape}")

    subject_unlabeled_feature = []
    subject_true_label = []
    
    # split into train and unlabeled data
    for index, subject_data in enumerate(subjects_train_feature):
        if unlabeled_size > 0:
            X_train, X_test, y_train, y_test= train_test_split(subject_data, subjects_train_label[index], test_size=unlabeled_size)
        else:
            X_train, y_train = subject_data, subjects_train_label[index]
            X_test, y_test = np.array([]),np.array([]) 
        subjects_train_feature[index] = X_train
        subjects_train_label[index] = y_train
        subject_unlabeled_feature.append(X_test)
        subject_true_label.append(y_test)
        
        print("Unlabeled data shape: ", X_test.shape, y_test.shape)
        print("Train data shape: ", X_train.shape, y_train.shape)
        if logger is not None:
            logger.info(f"Unlabeled data shape: {X_test.shape, y_test.shape}")
            logger.info(f"Train data shape: {X_train.shape, y_train.shape}")
        
    # return train data, test data, auxilary data, and unlabeled data
    return subjects_train_feature, subjects_train_label, subjects_test_feature, subjects_test_label, server_aux_data, server_aux_label, subject_unlabeled_feature, subject_true_label, global_X_test, global_y_test
