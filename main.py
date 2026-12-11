import argparse
import numpy as np
import torch
import random
import json
import datetime
import logging
import os
import math
import matplotlib
matplotlib.use('Agg')  # save figures without a display
import matplotlib.pyplot as plt

from timeit import default_timer as timer
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from client import Client, RegularDataset, test, clf_loss_each_class
from sampling import iid_sampling, non_iid_dirichlet_sampling
from utils import mkdirs, average_model, avg_meter, get_current_consistency_weight, model_dist
from model import init_weights, HARCNN, ClassifierLayer, SemanticModule
from noise_generation import random_noise_generation
from dataset import load_usc_had, load_pamap2, load_harbox, partition_data
import torch.nn as nn
import torch.nn.functional as F
import copy

def exponential_rampdown(epoch, total_epochs, start_value=0.95, end_value=0.3, decay_rate=2.0):
    """Exponential rampdown for pseudo-label threshold."""
    progress = min(epoch / total_epochs, 1.0)
    return end_value + (start_value - end_value) * math.exp(-decay_rate * progress)

def get_args():
    parser = argparse.ArgumentParser()
    # FL parameter & local training
    parser.add_argument('--algorithm', type=str, default='fednoel', help='algorithm to run: fednoel, robustfl, fedavg')
    parser.add_argument('--init_seed', type=int, default=27, help='Initial seed for randomization')
    parser.add_argument('--dataset', type=str, default='usc_had', help='Name of dataset: usc_had')
    parser.add_argument('--num_clients', type=int, default=30, help='Number of clients')
    parser.add_argument('--sample_fraction', type=float, default=1.0, help='fraction of clients to join per round')
    parser.add_argument('--local_epoch', type=int, default=5, help='Number of local epoch for each round')
    parser.add_argument('--batch_size', type=int, default=128, help='Number of batch size for each client')
    parser.add_argument('--n_round', type=int, default=100, help='Number of round')
    parser.add_argument('--device', type=str, default='cuda', help='device: cuda or cpu')
    parser.add_argument('--test_size', type=float, default=0.2, help='Test size for each client data')
    parser.add_argument('--server_data_per', type=float, default=0.08, help='aux data for server')
    parser.add_argument('--drop_last', action='store_true', help="whether to drop last batch in dataloader")
    # data transformation & embedding length
    parser.add_argument('--overlap_rate', type=float, default=0.0, help='Overlap rate for the segmentation')
    parser.add_argument('--embed_len', type=int, default=64, help='embedding size for projection')
    parser.add_argument('--unlabeled_size', type=float, default=0.0, help='Unlabeled data size for the remaining training data of each client')
    # model parameters
    parser.add_argument('--agg_type', type=str, default='numb_of_data', help='aggregation type: numb_of_clients, numb_of_data')
    parser.add_argument('--optimizer', type=str, default='adam', help='optimizer for the training: sgd, adam')
    parser.add_argument('--loss_fn', type=str, default='ce', help='loss function to use: ce')
    parser.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
    # Save & logging parameter
    parser.add_argument('--logdir', type=str, required=False, default="./logs/", help='Log directory path')
    parser.add_argument('--log_file_name', type=str, default=None, help='The log file name')
    parser.add_argument('--prefix_name', type=str, default='', help='prefix name for the log file')
    # methods specific parameter
    parser.add_argument('--warm_up_rounds', type=int, default=10, help='number of rounds for warm up(fednoro, fedelc, fedned)')
    #fednoel param
    parser.add_argument('--noisy_loss_weight', type=float, default=0.3, help='weight for the noisy loss')
    parser.add_argument('--model_conf_threshold', type=float, default=0.6, help='minimum noise level')
    parser.add_argument('--randomize_clean_data', type=float, default=0.5, help="randomize clean data to synthetic noisy for learning")
    parser.add_argument('--drop_noise_input', type=float, default=0.5, help="drop some of the label input in embedding learning to avoid reliance")
    # Split by data IID & non-IID parameter
    parser.add_argument('--iid', action='store_true', help='Set data split to IID or non-IID')
    parser.add_argument('--frac_noisy_clients', type=float, default=0.4, help='Fraction of clients with noisy labels')
    parser.add_argument('--p_noise', type=float, default=1.0, help='Partition of low and high noise classes, range: 0.0-1.0')
    parser.add_argument('--non_iid_prob', type=float, default=0.9, help='Probability of non-IID data')
    parser.add_argument('--prob_dirichlet', type=float, default=0.8, help='Probability of Dirichlet distribution')
    parser.add_argument('--noise_upper_bound', type=float, default=0.8, help='maximum noise level')
    parser.add_argument('--noise_lower_bound', type=float, default=0.4, help='minimum noise level')
    args = parser.parse_args()
    return args


if __name__ == "__main__":

    args = get_args()

    # set up logger
    mkdirs(args.logdir)

    time_now = datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")

    # set up subfolder for logging
    subfolder_name = args.prefix_name + f'{args.dataset}_{time_now}'
    mkdirs(os.path.join(args.logdir, subfolder_name))

    if args.log_file_name is None:
        argument_path = args.prefix_name + f'{args.dataset}_arguments-{time_now}.json'
    else:
        argument_path = args.prefix_name + args.log_file_name + '.json'
    with open(os.path.join(args.logdir,subfolder_name, argument_path), 'w') as f:
        json.dump(vars(args), f, indent=4)
        
    device = torch.device(args.device)
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    if args.log_file_name is None:
        args.log_file_name = args.prefix_name + f'{args.dataset}_log-{time_now}'
    log_path = args.log_file_name + '.log'
    logging.basicConfig(
        filename=os.path.join(args.logdir, subfolder_name, log_path),
        format='%(asctime)s %(levelname)-8s %(message)s',
        datefmt='%m-%d %H:%M', level=logging.DEBUG, filemode='w')

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.info(device)

    logger.info("#" * 100)

    seed = args.init_seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    random.seed(seed)


    def load_dataset(dataset_name, include_amplitude=False):
        # load subject dataset
        # default val unless specified
        conv_kernel_size = (9,1)
        if dataset_name == 'usc_had':
            # from proto har, freq = 100
            freq=100
            dataset_downsample = (2,2)
            conv_kernel_size= (6,1)
            included_classes = list(range(1, 13))#[1, 8, 9, 4, 5, 6] # WALKING Forward, Sitting, STANDING, Walking Upstairs,Walking Downstairs (index start from 1)
            sample_len = 512
            second_sample = round(sample_len/ freq,2)
            subjects_features, subject_labels, activity_names = load_usc_had(seq_length=freq, second=second_sample, included_class=included_classes, include_amplitude=include_amplitude, overlap_rate=args.overlap_rate)
        elif dataset_name == 'pamap':
            # from proto har, freq = 33
            freq = 33
            dataset_downsample = (2,2)
            conv_kernel_size= (9,1)
            included_classes = [1,2,3,4,5,6,7,12,13,16,17,24]
            sample_len = 171
            second_sample = round(sample_len / freq,2)
            subjects_features, subject_labels, activity_names = load_pamap2(seq_length=freq, second=second_sample, included_class=included_classes, include_amplitude=include_amplitude, overlap_rate=args.overlap_rate)
        elif dataset_name == 'harbox':
            # client 80 in harbox has a problem, the loss gets way too big
            freq=50
            dataset_downsample = (2,2)
            conv_kernel_size= (9,1)
            subjects_features, subject_labels, activity_names = load_harbox()
        else:
            # raise error
            raise ValueError(f"Dataset {dataset_name} not found")
        
        return subjects_features, subject_labels, activity_names, dataset_downsample, conv_kernel_size


    def fair_partition(data,label, num_clients, seed=42, prefix='test', logger=None):
        dict_users = iid_sampling(len(data), args.num_clients, seed)

        new_data , new_label = [], []
        for client_idx in range(num_clients):
            sample_idx = np.array(list(dict_users[client_idx]))
            new_data.append(data[sample_idx])
            new_label.append(label[sample_idx])
            
            print(f"total {prefix} data of client {client_idx} : {len(dict_users[client_idx])}")
            if logger is not None:
                logger.info(f"total {prefix} data of client {client_idx} : {len(dict_users[client_idx])}")
        
        return new_data, new_label


    # load subject dataset
    subjects_features, subject_labels, activity_names, downsample, conv_kernel_size = load_dataset(args.dataset,include_amplitude=False)

    # first partition by original data 
    subjects_train_feature, subjects_train_label, subjects_test_feature, subjects_test_label, server_aux_data, server_aux_label, subject_unlabeled_feature, subject_true_label, global_X_test, global_y_test = partition_data(subjects_features, subject_labels, args.test_size, args.server_data_per, args.unlabeled_size)


    # global side similar to client side
    global_X_test = np.concatenate(subjects_test_feature, axis=0)
    global_y_test = np.concatenate(subjects_test_label, axis=0)

    # combine subject_features into one
    combined_subjects_train_features = np.concatenate(subjects_train_feature, axis=0)
    combined_subject_train_labels = np.concatenate(subjects_train_label, axis=0)

    if args.iid:
        dict_users = iid_sampling(len(combined_subjects_train_features), args.num_clients, seed)
    else:
        dict_users = non_iid_dirichlet_sampling(y_train = combined_subject_train_labels, 
                                                num_classes= len(activity_names), 
                                                p=args.non_iid_prob, 
                                                num_users=args.num_clients, 
                                                seed = seed, 
                                                alpha_dirichlet=args.prob_dirichlet
        )
        
    # reset, since the number of clients now follow num_clients
    subjects_train_feature = []
    subjects_train_label = []

    for client_idx in range(args.num_clients):
        sample_idx = np.array(list(dict_users[client_idx]))
        subjects_train_feature.append(combined_subjects_train_features[sample_idx])
        subjects_train_label.append(combined_subject_train_labels[sample_idx])
        print(f"total training data of client {client_idx} : {len(dict_users[client_idx])}")
        logger.info("-" * 20)
        logger.info(f"total training data of client {client_idx} : {len(dict_users[client_idx])}")
        
    # for the test, and unlabeled data
    subjects_test_feature, subjects_test_label = fair_partition(np.concatenate(subjects_test_feature, axis=0), np.concatenate(subjects_test_label, axis=0), args.num_clients, seed, prefix='test', logger=logger)
    if args.unlabeled_size > 0:
        subject_unlabeled_feature, subject_true_label = fair_partition(np.concatenate(subject_unlabeled_feature, axis=0), np.concatenate(subject_true_label, axis=0), args.num_clients, seed,prefix='unlabeled', logger=logger)
    else:
        subject_unlabeled_feature = [[] for _ in range(args.num_clients)]
        subject_true_label = [[] for _ in range(args.num_clients)]

    # combined train feature
    combined_subjects_train_features = np.concatenate(subjects_train_feature, axis=0)


    noisy_client_idx = random.sample( list(range(len(subjects_train_label))), int(len(subjects_train_label) * args.frac_noisy_clients))
    print(f"Set of clients with noisy labels: {noisy_client_idx}")
    clean_client_idx = list(set(range(len(subjects_train_label))) - set(noisy_client_idx))

    # original clean label
    subjects_clean_label = copy.deepcopy(subjects_train_label)

    # create global model
    example_embed_model = HARCNN(conv_kernel_size= conv_kernel_size, channel_first=True, downsample=downsample)

    init_weights(example_embed_model,'xavier', 1.0)
    # get the size output of embedding model
    freq_data_shape= subjects_train_feature[0].shape[1:]
    with torch.no_grad():
        rand_input = torch.rand(1, *freq_data_shape)
        embed_out = example_embed_model(rand_input)
        embed_size = embed_out.size()[1]

    example_classifier = ClassifierLayer(embed_size, len(activity_names), head_out=args.embed_len)
    init_weights(example_classifier,'xavier', 1.0)


    def create_clients(args, client_id, embed_model, classifier, subject_train_feature, subject_train_label, subject_test_feature, subject_test_label, 
                    subject_unlabeled_feature, subject_unlabeled_label, activity_names):
        client = Client(client_config={
            "id": client_id,
            "device": args.device,
            "train_features": subject_train_feature,
            "train_labels": subject_train_label,
            "test_features": subject_test_feature,
            "test_labels": subject_test_label,
            "unlabeled_features": subject_unlabeled_feature,
            "unlabeled_true_label": subject_unlabeled_label,
            "embed_model":embed_model,
            "classifier":classifier,
            "batch_size": args.batch_size,
            "drop_last": args.drop_last,
            "n_class": len(activity_names),
            "criterion": args.loss_fn,
            "optimizer": args.optimizer,
        })
        return client


    def print_confusion_matrix(conf_matrix, logger = None, title="Noise level"):
        # Get all unique labels
        labels = sorted({label for client in conf_matrix.values() for label in client})

        # Print header
        header = "Client\\Label".ljust(12) + " ".join(f"{label:^8}" for label in labels)
        
        print(title)
        print(header)
        print("-" * len(header))
        if logger is not None:
            logger.info(title)
            logger.info(header)
            logger.info("-" * len(header))

        # Print each client's row
        for client, counts in conf_matrix.items():
            row = f"{client:<12}"  # Client index
            for label in labels:
                row += f"{counts.get(label, 0):^8}"  # Print count or 0 if missing
            print(row)
            if logger is not None:
                logger.info(row)


    #### generating noises
                
    subjects_train_label, client_label_indicator , client_noise_dict = random_noise_generation(subjects_train_label, 
                                                                                            noisy_client_idx, 
                                                                                            num_activities=len(activity_names), 
                                                                                            p_noise=args.p_noise, 
                                                                                            noise_lower_bound= args.noise_lower_bound,
                                                                                            noise_upper_bound = args.noise_upper_bound)

    print_confusion_matrix(client_noise_dict)


    global_test_dataset = RegularDataset(global_X_test, global_y_test)
    global_test_loader = torch.utils.data.DataLoader(global_test_dataset, batch_size=args.batch_size, shuffle=True)

    warm_up_epoch = args.warm_up_rounds

    # party that join per round
    client_indexes = list(range(len(subjects_train_feature)))
    n_party_per_round = int(len(client_indexes) * args.sample_fraction)
    party_list_rounds = []
    if n_party_per_round != len(client_indexes):
        for i in range(args.n_round):
            party_list_rounds.append(random.sample(client_indexes, n_party_per_round))
    else:
        for i in range(args.n_round):
            party_list_rounds.append(client_indexes)


    # classification loss function
    loss_fn = nn.CrossEntropyLoss()


    def fl_coefficients(clients, agg_type="numb_of_data"):
        if agg_type == "numb_of_clients":
            coefficients = [1/len(clients) for _ in range(len(clients))]
        elif agg_type == "numb_of_data":
            total_data = sum([len(client) for client in clients])
            coefficients = [len(client)/total_data for client in clients]
        return coefficients

    def global_proto_aggregation(local_protos_list, current_global_proto={}, update_type="sim"):
        agg_protos_label = dict()
        
        for local_protos in local_protos_list:
            
            for label in local_protos.keys():
                if label in agg_protos_label:
                    agg_protos_label[label].append(local_protos[label])
                else:
                    agg_protos_label[label] = [local_protos[label]]

        for [label, proto_list] in agg_protos_label.items():
            if len(proto_list) > 1:
                proto = 0 * proto_list[0].detach()
                if update_type == "sim" and label in current_global_proto:
                    ## get the list of similarity between the current global proto and the local proto
                    list_of_similarity = [F.cosine_similarity(current_global_proto[label], proto, dim=0).item() for proto in proto_list]
                    sum_of_similarity = sum(list_of_similarity)
                    for i_index, i in enumerate(proto_list):
                        proto += i.data * (list_of_similarity[i_index] / sum_of_similarity)
                    agg_protos_label[label] = proto
                else:
                    ## use regular avg update             
                    for i in proto_list:
                        proto += i.data
                    agg_protos_label[label] = proto / len(proto_list)
            else:
                agg_protos_label[label] = proto_list[0].detach()

        return agg_protos_label

    def fednoro_perclass_gmm_client_selection(clients, global_embed_model, global_classifier, num_of_class, device='cpu'):
            
        # get the contribution metrics of all clients
        metrics = np.zeros((len(clients), num_of_class)).astype("float")
        num = np.zeros((len(clients), num_of_class)).astype("float")
        for index,client in enumerate(clients):
            client.embed_model.load_state_dict(global_embed_model.state_dict())
            client.classifier.load_state_dict(global_classifier.state_dict())
            # client perform test using the global model
            loss_client = clf_loss_each_class(client.embed_model, client.classifier, client.train_loader, num_class=num_of_class,  device=device)
            num[index] = client.class_num_list
            metrics[index] = loss_client
        # divide by the numb class
        metrics = metrics / num
        # replace zero with min value found in the clients
        for i in range(metrics.shape[0]):
            for j in range(metrics.shape[1]):
                if np.isnan(metrics[i, j]):
                    #print(np.nanmin(metrics[:, j]))
                    metrics[i, j] = np.nanmin(metrics[:, j])

        # normalize each value by respective max and min
        for j in range(metrics.shape[1]):
            metrics[:, j] = (metrics[:, j]-metrics[:, j].min()) /             (metrics[:, j].max()-metrics[:, j].min())

        vote = []
        for i in range(9):
            pca = PCA(n_components=2)
            pca_metrics = pca.fit_transform(metrics)
            
            gmm = GaussianMixture(n_components=2, random_state=i).fit(pca_metrics)
            gmm_pred = gmm.predict(pca_metrics)
            noisy_clients = np.where(gmm_pred == np.argmax(np.sum(gmm.covariances_, axis=(1, 2)) ))[0]
            #noisy_clients = np.where(gmm_pred == np.argmax(gmm.means_.sum(1)))[0]
            
            noisy_clients = set(list(noisy_clients))
            vote.append(noisy_clients)
        cnt = []
        for i in vote:
            cnt.append(vote.count(i))
        noisy_clients = list(vote[cnt.index(max(cnt))])
        
        # transform indexes to client.id indexes
        noisy_clients = [clients[i].id for i in noisy_clients]
        
        
        return noisy_clients


    def measure_noisy_clients(predicted_clean_clients, predicted_noisy_clients,
                            true_clean_client_idx,true_noisy_client_idx):
        # positive case = true noisy clients, negative case = true clean clients
        total_clients = len(true_clean_client_idx) + len(true_noisy_client_idx)
        true_negative_number = len(set(predicted_clean_clients) & set(true_clean_client_idx))
        true_positive_number =  len(set(predicted_noisy_clients) & set(true_noisy_client_idx))
        false_negative_number = len(set(predicted_clean_clients) - set(true_clean_client_idx))
        false_positive_number =  len(set(predicted_noisy_clients) - set(true_noisy_client_idx))
        
        acc_noisy = (true_positive_number + true_negative_number) / total_clients
        precision_noisy = true_positive_number / (true_positive_number + false_positive_number) if (true_positive_number + false_positive_number) > 0 else 0
        recall_noisy = true_positive_number / (true_positive_number + false_negative_number) if (true_positive_number + false_negative_number) > 0 else 0
        f1_noisy = 2 * (precision_noisy * recall_noisy) / (precision_noisy + recall_noisy) if (precision_noisy + recall_noisy) > 0 else 0
        noisy_match_ratio = true_positive_number / len(true_noisy_client_idx) if len(true_noisy_client_idx) > 0 else 0
        
        return acc_noisy, precision_noisy, recall_noisy, f1_noisy, noisy_match_ratio


    def DAaggregate(clients, client_marker_noisy, global_embed_model, global_classifier, agg_type="numb_of_data"):
        client_embed_models = [client.embed_model for client in clients] 
        client_classifier_models = [client.classifier for client in clients]   
        coefficients = np.array(fl_coefficients(clients, agg_type))
        distance = np.zeros(len(client_classifier_models))
        
        clean_client_embed_models =  [d for d, i in zip(client_embed_models, client_marker_noisy) if i == 0]
        clean_client_classifier_models =  [d for d, i in zip(client_classifier_models, client_marker_noisy) if i == 0]
        
        if len(clean_client_embed_models) == 0:
            clean_client_embed_models = [global_embed_model]
            clean_client_classifier_models = [global_classifier]
            
        # update the distance of noisy clients
        for idx, marker in enumerate(client_marker_noisy):
            if marker == 1:
                dis = []
                for model_index, embed_model in enumerate(clean_client_embed_models):
                    calc = 0.0
                    dis.append(
                        model_dist(
                            copy.deepcopy(client_embed_models[idx].state_dict()), 
                            copy.deepcopy(embed_model.state_dict())
                            ) 
                        + model_dist(copy.deepcopy(client_classifier_models[idx].state_dict()), 
                                        copy.deepcopy(clean_client_classifier_models[model_index].state_dict())
                                        )
                        )
                distance[idx] = min(dis)
        
        # normalize distance
        max_dist = distance.max()
        if max_dist > 0:
            distance = distance / max_dist
        else:
            # If no noisy clients or all distances are zero
            distance = np.zeros_like(distance)
        
        # Adjust coefficients based on distance
        coefficients = coefficients * np.exp(-distance)
        coefficients = coefficients / coefficients.sum()
        
        #distance = distance / distance.max()
        #coefficients = coefficients * np.exp(-distance)
        #coefficients = coefficients / coefficients.sum()
        
        return coefficients


    ############################## FedAvg ##############################
    if args.algorithm == 'fedavg':
        start=timer()
        ## copy global model and classifier
        global_embed_model = copy.deepcopy(example_embed_model)
        global_classifier = copy.deepcopy(example_classifier)
        
        clients = []
        for idx in range(len(subjects_train_feature)):
            ## create the client model
            embed_model = copy.deepcopy(example_embed_model)
            classifier = copy.deepcopy(example_classifier)
            client = create_clients(
                args=args, client_id= idx, embed_model=  copy.deepcopy(example_embed_model), classifier=copy.deepcopy(example_classifier), 
                subject_train_feature=subjects_train_feature[idx], subject_train_label=subjects_train_label[idx], subject_test_feature=subjects_test_feature[idx], subject_test_label=subjects_test_label[idx], 
                subject_unlabeled_feature= subject_unlabeled_feature[idx], subject_unlabeled_label=subject_true_label[idx], activity_names=activity_names)
            
            ## append to the list
            clients.append(client)
        
        ## freeze global model
        for param in global_embed_model.parameters():    
            param.requires_grad = False
        for param in global_classifier.parameters():    
            param.requires_grad = False
            
        ## metrics
        metric_tracker = avg_meter()
        
        ## training clients 
        for epoch in range(args.n_round):
            clients_this_round = [clients[k] for k in party_list_rounds[epoch]]
            train_loss = 0.0
            acc = 0.0
            rec = 0.0
            f1 = 0.0
            prec = 0.0
            test_loss = 0.0
            for client in clients_this_round:
                print(f"Training client {client.id}...")
                logger.info(f"Training client {client.id}...")
                train_loss += client.solo_train(local_epoch=args.local_epoch, lr=args.lr, loss_fn = loss_fn)

            # average the client to update the global model
            coefficients = fl_coefficients(clients_this_round, args.agg_type)
            client_embed_models = [client.embed_model for client in clients_this_round] 
            global_embed_model = average_model(global_embed_model, client_embed_models, coefficients, args.device)
            client_classifier_models = [client.classifier for client in clients_this_round]    
            global_classifier = average_model(global_classifier, client_classifier_models, coefficients, args.device) 
            
            # test the global model
            global_results = test(global_embed_model, global_classifier,  testloader=global_test_loader, device=args.device, loss_fn=loss_fn)
            global_acc = global_results["acc"]
            global_rec = global_results["rec"]
            global_prec = global_results["prec"]
            global_f1 = global_results["f1"]
            
            for client in clients:
                # update model
                client.embed_model.load_state_dict(global_embed_model.state_dict())
                client.classifier.load_state_dict(global_classifier.state_dict())
                results = client.testing(client.embed_model, client.classifier)
                acc += results["acc"]
                rec += results["rec"]
                prec += results["prec"]
                f1 += results["f1"]
                test_loss += results["loss"]
                
            train_loss = train_loss / len(clients_this_round)
            test_loss = test_loss / len(clients)
            acc = acc / len(clients)
            rec = rec / len(clients)
            f1 = f1 / len(clients)
            prec = prec / len(clients)
            
            metric_tracker['train_loss'].append(train_loss)
            metric_tracker['test_loss'].append(test_loss)
            metric_tracker['acc'].append(acc)
            metric_tracker['f1'].append(f1)
            metric_tracker['rec'].append(rec)
            metric_tracker['prec'].append(prec)
            
            metric_tracker['global_acc'].append(global_acc)  
            metric_tracker['global_f1'].append(global_f1)
            metric_tracker['global_rec'].append(global_rec)
            metric_tracker['global_prec'].append(global_prec)
            
            print(f"-------------FedAvg: [{epoch}/{args.n_round}]---------------------")
            print(f"Accuracy: {acc} F1: {f1} Recall: {rec} Precision: {prec}")
            
            logger.info(f"-------------FedAvg: [{epoch}/{args.n_round}]---------------------")
            logger.info(f"Accuracy: {acc} F1: {f1} Recall: {rec} Precision: {prec}")
        
        end = timer()
        elapsed_time = end-start
        print(f"Elapsed time for FedAvg: {elapsed_time}")
        logger.info(f"Elapsed time for FedAvg: {elapsed_time}")

    ############################## RobustFL ##############################
    elif args.algorithm == 'robustfl':
        start = timer()
        ## for threshold
        tau = 0.5 # ma
        big_T = 15 # rounds before taking all sample
        T_pseudo = 10 # rounds to start using server pseudo label
        
        ## for lambda weight
        distance_loss_weight = 0.01
        entropy_loss_weight = 0.1
        
        ## copy global model and classifier
        global_embed_model = copy.deepcopy(example_embed_model)
        global_classifier = copy.deepcopy(example_classifier)
        #global_embed_model = copy.deepcopy(mr_feature_extractor)
        #global_classifier = copy.deepcopy(mr_classifier)
        
        ## metrics
        metric_tracker = avg_meter()
        
        ## global proto
        global_proto = dict()
        
        clients = []
        for idx in range(len(subjects_train_feature)):
            ## create the client model
            embed_model = copy.deepcopy(global_embed_model)
            classifier = copy.deepcopy(global_classifier)
            client = create_clients(
                args=args, client_id= idx, embed_model=  embed_model, classifier=classifier, 
                subject_train_feature=subjects_train_feature[idx], subject_train_label=subjects_train_label[idx], subject_test_feature=subjects_test_feature[idx], subject_test_label=subjects_test_label[idx], 
                subject_unlabeled_feature= subject_unlabeled_feature[idx], subject_unlabeled_label=subject_true_label[idx], activity_names=activity_names)
            
            ## append to the list
            clients.append(client)
        
        ## training clients 
        for epoch in range(args.n_round):
            clients_this_round = [clients[k] for k in party_list_rounds[epoch]]
            train_loss = 0.0
            acc = 0.0
            rec = 0.0
            f1 = 0.0
            prec = 0.0
            test_loss = 0.0
            
            ## count current threshold
            remember_rate_current = 1 - tau * min( (epoch+1) / big_T, 1) # epoch start from 0 , so increment by 1
            use_pseudo = True if epoch > T_pseudo else False
            
            list_of_local_protos = []
            for client in clients_this_round:
                print(f"Training client {client.id}...")
                logger.info(f"Training client {client.id}...")
                train_loss += client.robustfl_train(local_epoch=args.local_epoch, lr=args.lr,
                                    global_model=copy.deepcopy(global_embed_model), global_classifier=copy.deepcopy(global_classifier), 
                                    remember_rate = remember_rate_current, global_proto = global_proto, round_used_pseudo_label=use_pseudo,
                                    distance_loss_weight=distance_loss_weight, entropy_distance_weight=entropy_loss_weight)
                list_of_local_protos.append(client.local_proto)
                
            ## update global model
            coefficients = fl_coefficients(clients_this_round, args.agg_type)
            client_embed_models = [client.embed_model for client in clients_this_round] 
            global_embed_model = average_model(global_embed_model, client_embed_models, coefficients, args.device)
            client_classifier_models = [client.classifier for client in clients_this_round]    
            global_classifier = average_model(global_classifier, client_classifier_models, coefficients, args.device) 
            
            # test the global model
            global_results = test(global_embed_model, global_classifier,  testloader=global_test_loader, device=args.device, loss_fn=loss_fn)
            global_acc = global_results["acc"]
            global_rec = global_results["rec"]
            global_prec = global_results["prec"]
            global_f1 = global_results["f1"]
            
            for client in clients:
                # update model
                client.embed_model.load_state_dict(global_embed_model.state_dict())
                client.classifier.load_state_dict(global_classifier.state_dict())
                results = client.testing(client.embed_model, client.classifier)
                acc += results["acc"]
                rec += results["rec"]
                prec += results["prec"]
                f1 += results["f1"]
                test_loss += results["loss"]
                
            train_loss = train_loss / len(clients_this_round)
            test_loss = test_loss / len(clients)
            acc = acc / len(clients)
            rec = rec / len(clients)
            f1 = f1 / len(clients)
            prec = prec / len(clients)
            
            metric_tracker['train_loss'].append(train_loss)
            metric_tracker['test_loss'].append(test_loss)
            metric_tracker['acc'].append(acc)
            metric_tracker['f1'].append(f1)
            metric_tracker['rec'].append(rec)
            metric_tracker['prec'].append(prec)
            
            metric_tracker['global_acc'].append(global_acc)  
            metric_tracker['global_f1'].append(global_f1)
            metric_tracker['global_rec'].append(global_rec)
            metric_tracker['global_prec'].append(global_prec)
            
            ## update the global proto
            if len(global_proto) == 0:
                global_proto = global_proto_aggregation(list_of_local_protos, update_type='avg')
            else:
                #update  by distance
                global_proto = global_proto_aggregation(list_of_local_protos, current_global_proto=global_proto, update_type='sim')
            
            print(f"-------------RobustFL: [{epoch}/{args.n_round}]---------------------")
            print(f"Accuracy: {acc} F1: {f1} Recall: {rec} Precision: {prec}")
            
            logger.info(f"-------------RobustFL: [{epoch}/{args.n_round}]---------------------")
            logger.info(f"Accuracy: {acc} F1: {f1} Recall: {rec} Precision: {prec}")
        
        end = timer()
        elapsed_time = end-start
        print(f"Elapsed time for RobustFL: {elapsed_time}")
        logger.info(f"Elapsed time for RobustFL: {elapsed_time}")

    ############################## FedNoel ##############################
    elif args.algorithm == 'fednoel':
        ## copy global model and classifier=
        global_embed_model = SemanticModule(copy.deepcopy(example_embed_model), num_classes=len(activity_names), 
                                            data_flatten_size = torch.rand(1, *freq_data_shape).flatten().size()[0],
                                            label_encoding_size = 128, feature_encoder_size=128,
                                            dropout_rate=0.2)

        init_weights(global_embed_model,'xavier', 1.0)

        with torch.no_grad():
            rand_input = torch.rand(1, *freq_data_shape)
            embed_out = global_embed_model(rand_input)
            classifier_embed_size = embed_out.size()[1]

        global_classifier = ClassifierLayer(classifier_embed_size, len(activity_names), head_out=args.embed_len)
        init_weights(global_classifier,'xavier', 1.0)

        start=timer()

        clients = []
        for idx in range(len(subjects_train_feature)):
            ## create the client model
            embed_model = copy.deepcopy(global_embed_model)
            classifier = copy.deepcopy(global_classifier)
            client = create_clients(
                args=args, client_id= idx, embed_model=  embed_model, classifier=classifier, 
                subject_train_feature=subjects_train_feature[idx], subject_train_label=subjects_train_label[idx], subject_test_feature=subjects_test_feature[idx], subject_test_label=subjects_test_label[idx], 
                subject_unlabeled_feature= subject_unlabeled_feature[idx], subject_unlabeled_label=subject_true_label[idx], activity_names=activity_names)

            ## append to the list
            clients.append(client)

        ## metrics
        metric_tracker = avg_meter()
        corrected_label_percentange = []
        noisy_label_pred_percentage = []

        # pretrain a warm up fed avg model
        for epoch in range(warm_up_epoch):
            clients_this_round = [clients[k] for k in party_list_rounds[epoch]]
            #clients_this_round = clients

            train_loss = 0.0
            acc = 0.0
            rec = 0.0
            f1 = 0.0
            prec = 0.0
            test_loss = 0.0

            label_pred_acc = []

            Loss_clients = [ list(np.zeros(len(client.raw_data))) for client in clients]

            for client in clients_this_round:
                # update model
                client.embed_model.load_state_dict(global_embed_model.state_dict())
                client.classifier.load_state_dict(global_classifier.state_dict())

                #print(f"Training client {client.id}...")
                temp_loss = client.logit_adjust_train(local_epoch=args.local_epoch, lr=args.lr)
                train_loss += temp_loss

                if client.id in noisy_client_idx:
                    # accuracy of the used label
                    label_acc = np.sum(client.raw_label == subjects_clean_label[client.id]) / len(subjects_clean_label[client.id])
                    label_pred_acc.append(label_acc)

            mean_label_accuracy = np.mean(label_pred_acc) 
            corrected_label_percentange.append(mean_label_accuracy)         

            #print('round train_loss', train_loss / len(clients_this_round))

            # average the client to update the global model
            coefficients = fl_coefficients(clients_this_round, args.agg_type)
            client_embed_models = [client.embed_model for client in clients_this_round] 
            global_embed_model = average_model(global_embed_model, client_embed_models, coefficients, args.device)
            client_classifier_models = [client.classifier for client in clients_this_round]    
            global_classifier = average_model(global_classifier, client_classifier_models, coefficients, args.device) 

            # for tracking metrics
            # test the global model
            global_results = test(global_embed_model, global_classifier,  testloader=global_test_loader, device=args.device, loss_fn=loss_fn)
            global_acc = global_results["acc"]
            global_rec = global_results["rec"]
            global_prec = global_results["prec"]
            global_f1 = global_results["f1"] 

            for client in clients:
                # update model
                stage_1_embed_model_weight = copy.deepcopy(global_embed_model.state_dict())
                stage_1_classifier_model_weight = copy.deepcopy(global_classifier.state_dict())
                client.embed_model.load_state_dict(global_embed_model.state_dict())
                client.classifier.load_state_dict(global_classifier.state_dict())
                results = client.testing(global_embed_model, global_classifier)
                acc += results["acc"]
                rec += results["rec"]
                prec += results["prec"]
                f1 += results["f1"]
                test_loss += results["loss"]

            train_loss = train_loss / len(clients_this_round)
            test_loss = test_loss / len(clients)
            acc = acc / len(clients)
            rec = rec / len(clients)
            f1 = f1 / len(clients)
            prec = prec / len(clients)

            metric_tracker['train_loss'].append(train_loss)
            metric_tracker['test_loss'].append(test_loss)
            metric_tracker['acc'].append(acc)
            metric_tracker['f1'].append(f1)
            metric_tracker['rec'].append(rec)
            metric_tracker['prec'].append(prec)

            metric_tracker['global_acc'].append(global_acc)  
            metric_tracker['global_f1'].append(global_f1)
            metric_tracker['global_rec'].append(global_rec)
            metric_tracker['global_prec'].append(global_prec)

            print(f"-------------FedNoel: [{epoch+1}/{args.n_round}]---------------------")
            print(f"Accuracy: {acc} F1: {f1} Recall: {rec} Precision: {prec}")

            logger.info(f"-------------FedNoel: [{epoch+1}/{args.n_round}]---------------------")
            logger.info(f"Accuracy: {acc} F1: {f1} Recall: {rec} Precision: {prec}")

        # detect the current noisy clients
        noisy_clients = fednoro_perclass_gmm_client_selection(clients, global_embed_model, global_classifier, len(activity_names), device=args.device)

        # summary of detected noisy clients
        print(f"selected noisy clients: {sorted(noisy_clients)}, real noisy clients: {sorted(noisy_client_idx)}")

        clean_clients = list(set(np.arange(len(clients))) - set(noisy_clients))
        acc_noisy, precision_noisy, recall_noisy, f1_noisy, noisy_match_ratio = measure_noisy_clients(clean_clients, noisy_clients,
                                                                                                    clean_client_idx, noisy_client_idx)

        print(f"Noisy client performance: acc: {round(acc_noisy, 2)}, precision: {round(precision_noisy, 2)}, recall: {round(recall_noisy, 2)}, f1: {round(f1_noisy, 2)}, noisy_match_ratio: {round(noisy_match_ratio, 2)}")
        logger.info(f"Noisy client performance: acc: {round(acc_noisy, 2)}, precision: {round(precision_noisy, 2)}, recall: {round(recall_noisy, 2)}, f1: {round(f1_noisy, 2)}, noisy_match_ratio: {round(noisy_match_ratio, 2)}")

        print(f"selected clean clients: {clean_clients}")

        clean_client_confusion_matrix = []
        list_of_local_protos = []
        for client in clients:
            # NOTE: alternative: maybe not only the client clients, but all clients to get the noise transition
            if client.id in clean_clients: # range(len(clients)) clean_clients:
                raw_embed_model = copy.deepcopy(global_embed_model)
                #init_weights(raw_embed_model,'xavier', 1.0)
                raw_classifier = copy.deepcopy(global_classifier)
                #init_weights(raw_classifier,'xavier', 1.0)

                # update the embed model and classifier
                _ , client_cf_matrix = client.fine_tune_with_early_stopping(local_epoch = 1, 
                                                                            lr=0.00001,
                                                                            val_por = 0.3,
                                                                            embed_model=raw_embed_model,
                                                                            classifier=raw_classifier,
                                                                            num_class= len(activity_names),
                                                                            get_confusion_matrix = True)
                # get the local protos
                client.local_proto = client.get_local_proto(client.train_loader)
                list_of_local_protos.append(client.local_proto)

                clean_client_confusion_matrix.append(client_cf_matrix)

        # average of the confusion matrix
        cms = np.stack(clean_client_confusion_matrix)
        sum_cm = np.sum(cms, axis=0)
        row_sums = sum_cm.sum(axis=1, keepdims=True)
        epsilon = 1e-12
        clean_client_confusion_matrix = sum_cm / (row_sums + epsilon)

        eps = 1e-8
        gamma = 1.0      # < 1.0 gives smoothing; try 0.5 ~ 0.8
        alpha = 0.2      # optional additional uniform smoothing
        noise_possible_transition = clean_client_confusion_matrix.copy()
        noise_possible_transition += eps

        for j in range(len(activity_names)):

            noise_possible_transition[j, j] = eps
            row = noise_possible_transition[j].copy()
            row = np.power(row, gamma)
            row[j] = 0.0
            num_classes = len(activity_names)
            uniform = np.ones(num_classes)
            uniform[j] = eps
            uniform = uniform / np.sum(uniform)
            row = (1 - alpha) * row + alpha * uniform
            row[j] = eps
            row = row / np.sum(row)

            noise_possible_transition[j] = row

        print(f"Possible noise transition matrix: {noise_possible_transition}")
        logger.info(f"Possible noise transition matrix: {noise_possible_transition}")

        global_embed_model.load_state_dict(stage_1_embed_model_weight)
        global_classifier.load_state_dict(stage_1_classifier_model_weight)
        for client in clients:
            client.embed_model.load_state_dict(global_embed_model.state_dict())
            client.classifier.load_state_dict(global_classifier.state_dict())

        for client in clients:
            # initialize the pseudo label
            client.create_learnable_pseudo_label(K=1.0)

        for epoch in range(warm_up_epoch, args.n_round):
            clients_this_round = [clients[k] for k in party_list_rounds[epoch]]
            utillized_clients = []

            train_loss = 0.0
            acc = 0.0
            rec = 0.0
            f1 = 0.0
            prec = 0.0
            test_loss = 0.0

            total_data = 0

            #current_confidence_threshold = args.model_conf_threshold
            current_confidence_threshold = exponential_rampdown(epoch-warm_up_epoch, 
                                                                args.n_round-warm_up_epoch,
                                                                start_value=0.95, 
                                                                end_value=args.model_conf_threshold, 
                                                                decay_rate=1.0)

            #current_noisy_loss_weight = args.noisy_loss_weight
            current_noisy_loss_weight = get_current_consistency_weight(epoch, begin = 50, end= 100) * args.noisy_loss_weight

            clients_noisy_prediction_acc = []
            label_pred_acc = []

            client_marker_noisy=[]
            list_of_local_protos = []
            for client in clients_this_round:
                print(f"Training client {client.id}...")

                # for measurement purpose
                raw_mask = np.zeros(len(subjects_clean_label[client.id]))
                used_label = np.zeros(len(subjects_clean_label[client.id]))
                model_confidence = F.softmax(client.pseudo_label, dim=1).detach()
                model_confidence = model_confidence.cpu().detach()


                if client.id in clean_clients:


                    client_loss,raw_mask, used_label, model_confidence = client.clean_client_noise_embed_learning(
                                                                                        local_epoch = args.local_epoch, 
                                                                                        lr= args.lr, 
                                                                                        noise_possible_transition = noise_possible_transition,
                                                                                        global_embed_model=global_embed_model, global_classifier=global_classifier,
                                                                                        num_class=len(activity_names), return_output=True, 
                                                                                        randomize_clean_data= args.randomize_clean_data, drop_noise_input = args.drop_noise_input)

                    train_loss += client_loss

                    client_marker_noisy.append(0)     
                    utillized_clients.append(client)

                else:
                    # noisy client
                    #"""
                    client_loss,raw_mask, used_label, model_confidence  = client.noisy_client_learning(
                                                                            local_epoch = args.local_epoch, lr= args.lr,  
                                                                            num_class=len(activity_names),
                                                                            global_embed_model=copy.deepcopy(global_embed_model), 
                                                                            global_classifier=copy.deepcopy(global_classifier),
                                                                            return_output=True,
                                                                            drop_noise_input=args.drop_noise_input,
                                                                            noisy_loss_weight = current_noisy_loss_weight
                                                                            )
                    train_loss += client_loss
                    #"""
                    softmax_learnable_pseudo = F.softmax(client.pseudo_label, dim=1)
                    used_label = torch.argmax(softmax_learnable_pseudo, dim=1).detach().cpu().numpy()

                    ## update pseudo label

                    list_idx = np.arange(len(client.client_config["train_labels"]))
                    data_with_idx = RegularDataset(client.client_config["train_features"],
                                                client.client_config["train_labels"],
                                                idx_list= list_idx)
                    # shuffle the dataset
                    loader = torch.utils.data.DataLoader(data_with_idx,
                                                        batch_size = client.client_config["batch_size"]
                                                        )

                    merged_local_labels, model_confidence = client.update_october_mixture_pseudo_embed_model(
                                                                                                    loader, 
                                                                                                    threshold_confidence=current_confidence_threshold,
                                                                                                    return_model_confidence = True
                                                                                                    )
                    client.pseudo_label = merged_local_labels * 1.0

                    client_marker_noisy.append(1)
                    utillized_clients.append(client)

                if client.id in noisy_client_idx:
                        # accuracy of the used label
                    label_acc = np.sum(used_label == subjects_clean_label[client.id]) / len(subjects_clean_label[client.id])
                    label_pred_acc.append(label_acc)
                    print(f"Noisy Client {client.id} used label accuracy: {label_acc}")

                    ## measure the correct binary label
                    ### reverse the mask since originally the true mask marks the noisy data
                    client_true_clean_label_mask = ~client_label_indicator[client.id].astype(bool)
                    accuracy = np.sum(raw_mask == client_true_clean_label_mask) / len(raw_mask)
                    clients_noisy_prediction_acc.append(accuracy)

                    print(f"Noisy Client {client.id} predicted noise accuracy: {accuracy}")

            # measurement
            corrected_label_percentange.append(np.mean(label_pred_acc))
            noisy_label_pred_percentage.append(np.mean(clients_noisy_prediction_acc))
            print(f"True Noisy Clients used label accuracy: {np.mean(label_pred_acc)}")
            print(f"True Noisy Clients average noise prediction accuracy: {np.mean(clients_noisy_prediction_acc)}")
            logger.info(f"True Noisy Clients used label accuracy: {np.mean(label_pred_acc)}")
            logger.info(f"True Noisy Clients average noise prediction accuracy: {np.mean(clients_noisy_prediction_acc)}")

            # average the client to update the global model
            client_embed_models = [client.embed_model for client in utillized_clients] 
            client_classifier_models = [client.classifier for client in utillized_clients]    

        #"""     
            # DaAgg
            ## NOTE: DaAgg, error if all clients are clean

            coefficients = DAaggregate(utillized_clients, client_marker_noisy,
                                    global_embed_model=global_embed_model, global_classifier=global_classifier,
                                    agg_type=args.agg_type)

            # update model
            global_embed_model = average_model(global_embed_model, client_embed_models, coefficients, args.device)
            global_classifier = average_model(global_classifier, client_classifier_models, coefficients, args.device) 

            # test the global model
            global_results = test(global_embed_model, global_classifier,  testloader=global_test_loader, device=args.device, loss_fn=loss_fn)
            global_acc = global_results["acc"]
            global_rec = global_results["rec"]
            global_prec = global_results["prec"]
            global_f1 = global_results["f1"]

            for client in clients:
                # update model
                client.embed_model.load_state_dict(global_embed_model.state_dict())
                client.classifier.load_state_dict(global_classifier.state_dict())
                results = client.testing(client.embed_model, client.classifier)
                acc += results["acc"]
                rec += results["rec"]
                prec += results["prec"]
                f1 += results["f1"]
                test_loss += results["loss"]

            train_loss = train_loss / len(clients_this_round)
            test_loss = test_loss / len(clients)
            acc = acc / len(clients)
            rec = rec / len(clients)
            f1 = f1 / len(clients)
            prec = prec / len(clients)

            metric_tracker['train_loss'].append(train_loss)
            metric_tracker['test_loss'].append(test_loss)
            metric_tracker['acc'].append(acc)
            metric_tracker['f1'].append(f1)
            metric_tracker['rec'].append(rec)
            metric_tracker['prec'].append(prec)

            metric_tracker['global_acc'].append(global_acc)  
            metric_tracker['global_f1'].append(global_f1)
            metric_tracker['global_rec'].append(global_rec)
            metric_tracker['global_prec'].append(global_prec)

            print(f"-------------FedNoel: [{epoch+1}/{args.n_round}]---------------------")
            print(f"Accuracy: {acc} F1: {f1} Recall: {rec} Precision: {prec}")

            logger.info(f"-------------FedNoel: [{epoch+1}/{args.n_round}]---------------------")
            logger.info(f"Accuracy: {acc} F1: {f1} Recall: {rec} Precision: {prec}")

        end=timer()
        print(f"Total training time: {end - start} seconds")
        logger.info(f"Total training time: {end - start} seconds")

        logger.info(f'Label accuracy:{corrected_label_percentange}')
        logger.info(f'Noisy predict accuracy:{noisy_label_pred_percentage}')

        # label accuracy of the true noisy clients over rounds
        print(corrected_label_percentange[-1])
        fig, ax = plt.subplots()
        ax.plot(list( range( len(corrected_label_percentange) ) ), corrected_label_percentange, label="")
        ax.set(xlabel='Epochs', ylabel="Label Accuracy", title=f'Label accuracy of noisy clients over epochs')
        fig.savefig(os.path.join(args.logdir, subfolder_name, f"{args.dataset}_fednoel_label_accuracy.png"))
        plt.close(fig)


    acc_last = round(metric_tracker['acc'][-1], 4)
    f1_last = round(metric_tracker['f1'][-1], 4)
    rec_last = round(metric_tracker['rec'][-1], 4)
    prec_last = round(metric_tracker['prec'][-1], 4)
    filename = os.path.join(args.logdir, f"{args.dataset}_{args.frac_noisy_clients}_{args.noise_lower_bound}_{args.noise_upper_bound}_grid_results.txt") 

    file_exists = os.path.exists(filename)

    with open(filename, "a") as f:
        if not file_exists:
            # Write header only once
            f.write("dataset,algorithm,seed,noisy_loss_weight,randomize_clean_data,drop_noise_input,warm_up_rounds,acc,f1,recall,prec\n")
        # Write one experiment's result
        f.write(
            f"{args.dataset},{args.algorithm},{args.init_seed},{args.noisy_loss_weight},{args.randomize_clean_data},{args.drop_noise_input},{args.warm_up_rounds},{acc_last},{f1_last},{rec_last},{prec_last}\n"
        )

    logger.info(f"acc: {metric_tracker['acc']}" )
    logger.info(f"f1: {metric_tracker['f1']}")
    logger.info(f"rec: {metric_tracker['rec']}" )
    logger.info(f"prec: {metric_tracker['prec']}" )

