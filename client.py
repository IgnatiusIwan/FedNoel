import torch
import torch.nn as nn
import numpy as np
import copy

from torch.nn import functional as F
from torch.utils.data import random_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from loss_function.logit_adjust import LogitAdjust
from augmentation import time_warp


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0, verbose=False):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.verbose = verbose

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
            
class RegularDataset(torch.utils.data.Dataset):
    def __init__(self, data, label, mask=None, idx_list=None):
        self.data = data
        self.label = label
        self.idx_list = idx_list
        if mask is not None:
            self.mask = mask
        else:
            self.mask = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        label = self.label[idx]
        data = torch.from_numpy(self.data[idx]).float()
        
        # TODO: find a nice way to generalize the output list
        if self.idx_list is not None and self.mask is not None:
            idx = self.idx_list[idx]
            mask = self.mask[idx]
            return data, label, mask, idx
        elif self.mask is not None:
            mask = self.mask[idx]
            return data, label, mask
        elif self.idx_list is not None:
            idx = self.idx_list[idx]
            return data, label, idx
            
        return data, label

    
def create_augmented_data(augmentation_list, data=None, label=None, sigma=0.1):
    # augment the data
    mr_aug_data = []
    mr_aug_label = []

    for aug in augmentation_list:
        if aug == 'timewarp':
            mr_aug_data.append(time_warp(data, sigma=sigma))
            mr_aug_label.append(label)

    mr_aug_data = np.concatenate(mr_aug_data, axis=0)
    mr_aug_label = np.concatenate(mr_aug_label, axis=0)

    return mr_aug_data, mr_aug_label


class Client():
    def __init__(self, client_config:dict):
        # client config as dict to make configuration dynamic
        # you can call with:
        # Client(client_config={
        #    "id": client id,
        #    "device": device used to train
        #    "train_data": Tensordataset consisting of feature and label
        #    "batch_size": the batch size    
        #})
        self.id = client_config["id"]
        
        self.raw_data = client_config["train_features"]
        self.raw_label = client_config["train_labels"]
        self.client_config = client_config

        self.train_dataset = RegularDataset(client_config["train_features"], client_config["train_labels"])
        self.train_loader = torch.utils.data.DataLoader(self.train_dataset, batch_size=client_config["batch_size"], shuffle=True, drop_last=client_config['drop_last'])
        
        self.test_dataset = RegularDataset(client_config["test_features"], client_config["test_labels"])
        self.test_loader = torch.utils.data.DataLoader(self.test_dataset, batch_size=client_config["batch_size"], shuffle=True)
        
        self.unlabeled_dataset = client_config["unlabeled_features"]
        
        # get the number of data in each classes
        self.class_num_list = np.array([0] * self.client_config["n_class"])
        for cls_idx in range(len(self.class_num_list)):
            self.class_num_list[cls_idx] = np.count_nonzero(self.raw_label == cls_idx)
               
        self.device = client_config["device"]
        self.embed_model= client_config["embed_model"]
        self.classifier = client_config["classifier"]
        
        if client_config["criterion"] == "ce":
            self.loss_fn = nn.CrossEntropyLoss()
            
        
        
        ## local prototype
        self.local_proto = dict()
        
    def __len__(self):
        """Return a total size of the client's local data."""
        return len(self.train_loader.sampler)
    

    def create_learnable_pseudo_label(self, data=None, K=10.0):
        if data is None:
            data = self.raw_label
            
        # initialize a tensor of zeros that follow the shape of label dimension
        self.pseudo_label = np.zeros((data.shape[0], self.client_config["n_class"]))
        # set the element indicated by data as 1
        for index, value in enumerate(self.pseudo_label):
            value[data[index]] = 1.0 * K  
            
        # change to tensor
        self.pseudo_label = torch.from_numpy(self.pseudo_label).float()
        #self.pseudo_label = nn.Parameter(self.pseudo_label)
        
        
    def get_local_proto(self, dataloader, embed_model=None, classifier=None):
        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier
        
        # freeze the classification layer of the classifier
        embed_model.to(self.device)
        classifier.to(self.device)
        embed_model.eval()
        classifier.eval()
        
        local_proto = {}
        with torch.no_grad():
            for data, target in dataloader:
                data = data.float().to(self.device)
                embeddings = embed_model(data)
                proto, _ = classifier(embeddings, return_proto=True)
                
                for idx, label in enumerate(target):
                    if label.item() not in local_proto:
                        local_proto[label.item()] = []
                        local_proto[label.item()].append(proto[idx, :].cpu().detach())
                    else:
                        local_proto[label.item()].append(proto[idx, :].cpu().detach())
        
        # average the prototype
        for label in local_proto.keys():
            local_proto[label] = torch.mean(torch.stack(local_proto[label]), dim=0)
        
        embed_model.to("cpu")
        classifier.to("cpu")
        
        return local_proto
        

    def create_optimizer(self, parameters, lr, weight_decay=0.0, momentum=0.9):
        if self.client_config["optimizer"] == 'sgd':
            opt = torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay, momentum=momentum)
        elif self.client_config["optimizer"] == 'adam':
            opt = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
        return opt
    
        
    def fine_tune_with_early_stopping(self, local_epoch, lr=0.0001, embed_model=None, classifier=None, num_class=None, val_por=0.2, loss_fn=nn.CrossEntropyLoss(), patience=5, get_confusion_matrix=False):
        """ Fine tune model with early stopping if not improving """
        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier
            
        early_stopping = EarlyStopping(patience=patience, verbose=True)
        
        # Define split sizes (e.g., 80% train, 20% val)
        val_size = int(val_por * len(self.train_dataset))
        train_size = len(self.train_dataset) - val_size

        # Split the dataset
        train_dataset, val_dataset = random_split(self.train_dataset, [train_size, val_size])

        # Create data loaders
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.client_config["batch_size"], shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.client_config["batch_size"], shuffle=False)
        
        criterion = loss_fn
        opt = self.create_optimizer(list(embed_model.parameters()) + list(classifier.parameters()), lr=lr)

        overall_loss = 0.0
        for epoch in range(local_epoch):
            train_loss = 0.0
            embed_model.to(self.device)
            classifier.to(self.device)
            embed_model.train()
            classifier.train()
            for data,target in train_loader:
                ## move data to device
                data, target = data.float().to(self.device), target.long().to(self.device)
                
                opt.zero_grad()
                embeddings = embed_model(data)
                prediction = classifier(embeddings)
                loss = criterion(prediction, target)

                loss.backward()
                nn.utils.clip_grad_norm_( list(embed_model.parameters())+list(classifier.parameters()), 50 )
                opt.step()
                
                train_loss += loss.item()*data.size(0)
            
            # validation loss
            if get_confusion_matrix:
                results, cf_matrix = test(embed_model, classifier, val_loader, num_class=num_class, get_confusion_matrix=get_confusion_matrix)
            else:
                results = test(embed_model, classifier, val_loader)
            
            early_stopping(results["loss"])
            
            train_loss = train_loss/len(train_loader.sampler)
            overall_loss += train_loss
            
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break
        
        overall_loss= overall_loss / local_epoch
        embed_model.to("cpu")
        classifier.to("cpu")
        
        if get_confusion_matrix:
            return overall_loss, cf_matrix
        else:
            return overall_loss
    
    
    def logit_adjust_train(self, local_epoch, lr, embed_model=None, classifier=None):
        """Train the local model on the local dataset."""
        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier
            
        criterion = LogitAdjust(cls_num_list=self.class_num_list, device= self.device)
        opt = self.create_optimizer(list(embed_model.parameters()) + list(classifier.parameters()), lr=lr)
        
        embed_model.to(self.device)
        classifier.to(self.device)
        embed_model.train()
        classifier.train()
        
        train_loss = 0.0
        for epoch in range(local_epoch):
            for data,target in self.train_loader:
                ## move data to device
                data, target = data.float().to(self.device), target.long().to(self.device)
                
                opt.zero_grad()
                embeddings = embed_model(data)
                prediction = classifier(embeddings)

                loss = criterion(prediction, target)
                loss.backward()
                
                nn.utils.clip_grad_norm_( list(embed_model.parameters())+list(classifier.parameters()), 50 )
                opt.step()
                train_loss += loss.item()*data.size(0)
                
                
        train_loss = train_loss/len(self.train_loader.sampler)
        embed_model.to("cpu")
        classifier.to("cpu")
        
        return train_loss
    

    def robustfl_train(self, local_epoch, lr, global_model, global_classifier, global_proto, 
                       remember_rate, round_used_pseudo_label=False, distance_loss_weight=0.1, entropy_distance_weight=0.1):
        
        ## check the global proto
        if len(global_proto) == 0:
            ## get the current proto as local proto
            self.local_proto = self.get_local_proto(dataloader=self.train_loader)
            pass
        else:
            self.local_proto = global_proto
        
        ## obtain pseudo label by using the global model
        global_model.to(self.device)
        global_classifier.to(self.device)
        global_model.eval()
        global_classifier.eval()
        
        self.embed_model.to(self.device)
        self.classifier.to(self.device)
        
        criterion = nn.CrossEntropyLoss(reduction='none')
    
        dataset = self.train_dataset
        
        overall_loss = 0.0
        for epoch in range(local_epoch):
            train_loss = 0.0
            # shuffle the dataset
            train_loader = torch.utils.data.DataLoader(dataset, batch_size=self.client_config["batch_size"], shuffle=True, drop_last=self.client_config['drop_last'])
            for data, target in train_loader:
                data = data.float().to(self.device)
                target = target.long().to(self.device)
                
                batch_proto = {}
                ## obtain the small lost set
                with torch.no_grad():
                    self.embed_model.eval()
                    self.classifier.eval()
                    
                    feat = self.embed_model(data)
                    proto, pred = self.classifier(feat, return_proto=True)
                    loss_for_updating_proto = criterion(pred, target)
                    
                    ## calcualte pseudo label using the global model
                    global_feat = global_model(data)
                    global_pred = global_classifier(global_feat)
                    softmax_pred = F.softmax(global_pred, dim=1)
                    pseudo_label = torch.argmax(softmax_pred, dim=1)
                    pseudo_label = pseudo_label.detach()
                
                if not round_used_pseudo_label:
                    pseudo_label = target
                    
                ## get the mask for determining to use ground truth or pseudo label
                ### calculate similarity between current proto and local proto
                
                ## Convert dictionary to tensor (sorted by key)
                label_keys = sorted(self.local_proto.keys())
                label_embeddings = torch.stack([self.local_proto[k] for k in label_keys])  # [num_labels, feature_dim]

                # Compute cosine similarity
                features_norm = F.normalize(proto, p=2, dim=1) # [B, D]
                label_embeddings_norm = F.normalize(label_embeddings, p=2, dim=1).to(self.device) # [L, D]
                cos_sim = torch.matmul(features_norm, label_embeddings_norm.T)   # [B, L]

                # Get predicted label indices
                pred_idx = torch.argmax(cos_sim, dim=1)   # [B]

                # Map back to actual label keys
                pred_labels = torch.tensor([label_keys[i.item()] for i in pred_idx]).to(self.device)
                                
                ## create the mask
                ## mark 1 if the predicted label is the same as ground truth label, else 0
                label_mask = pred_labels == target
                                
                ## update the model using 
                ### cross entropy loss
                self.embed_model.train()
                self.classifier.train()
                opt = self.create_optimizer(list(self.embed_model.parameters()) + list(self.classifier.parameters()), lr=lr)
                
                opt.zero_grad()
                embeddings = self.embed_model(data)
                model_proto, prediction = self.classifier(embeddings, return_proto=True)
                
                # loss using ground truth
                cl_loss_gt = criterion(prediction, target)
                # loss using pseudo label
                cl_loss_pseudo = criterion(prediction, pseudo_label)
                loss = cl_loss_gt * label_mask.float() + cl_loss_pseudo * (~label_mask).float()
                loss = loss.mean()  # average loss over the batch
                
                #print(f"CE loss: {loss.item()}")
                
                ## distance loss with local proto
                distance_losses = []
                for idx, label in enumerate(target):
                    distance_losses.append(
                        F.mse_loss(model_proto[idx], 
                                   self.local_proto[label.item()].detach().to(self.device))
                    )
                ## multiply the loss with mask
                distance_loss = torch.stack(distance_losses) * label_mask.float()
                distance_loss = distance_loss.mean()  # average loss over the batch
                
                #print(f"Distance loss: {distance_loss.item()}")
                
                loss += distance_loss_weight*distance_loss
                
                ## entropy loss
                softmax_pred = F.softmax(prediction, dim=1)
                entropy_loss = -torch.mean(torch.sum(F.log_softmax(prediction, dim=1) * softmax_pred, dim=1))
                
                #print(f"Entropy loss: {entropy_loss.item()}")
                loss += entropy_distance_weight*entropy_loss
                
                loss.backward()
                nn.utils.clip_grad_norm_( list(self.embed_model.parameters())+list(self.classifier.parameters()), 50 )
                
                opt.step()
                train_loss += loss.item()*data.size(0)
                
                ## update local proto         
                ## argsort
                ind_sorted = torch.argsort(loss_for_updating_proto.data)
                sorted_proto = proto[ind_sorted]
                sorted_target = target[ind_sorted]
                ## how many data to remember
                num_remember = int(remember_rate * len(data))
                sorted_proto = sorted_proto[:num_remember]
                sorted_target = sorted_target[:num_remember]
                
                ## get batch proto
                for idx, label in enumerate(sorted_target):
                    if label.item() not in batch_proto:
                        batch_proto[label.item()] = []
                        batch_proto[label.item()].append(sorted_proto[idx, :].cpu().detach())
                    else:
                        batch_proto[label.item()].append(sorted_proto[idx, :].cpu().detach())
        
                # average the prototype
                for label in batch_proto.keys():
                    batch_proto[label] = torch.mean(torch.stack(batch_proto[label]), dim=0)
                    
                ## update local proto using moving average
                for label in batch_proto.keys():
                    ## calculate the similarity between current proto and batch proto
                    current_proto = self.local_proto[label] 
                    batch_label_proto = batch_proto[label]
                    similarity = F.cosine_similarity(batch_label_proto,current_proto, dim=0).item()
                    
                    self.local_proto[label] = (1-similarity) * current_proto + similarity * batch_label_proto
                    
            train_loss = train_loss/len(self.train_loader.sampler)
            overall_loss += train_loss
            
        overall_loss = overall_loss / local_epoch
        self.embed_model.to("cpu")
        self.classifier.to("cpu")
        del global_model
        del global_classifier
        
        return overall_loss
    
                    
    def solo_train(self, local_epoch, lr, embed_model=None, classifier=None, train_dataloader=None, loss_fn=nn.CrossEntropyLoss()):
        """Train the local model on the local dataset."""
        if train_dataloader is None:
            train_dataloader = self.train_loader
        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier
        
        criterion = loss_fn
        opt = self.create_optimizer(list(embed_model.parameters()) + list(classifier.parameters()), lr=lr)
        
        embed_model.to(self.device)
        classifier.to(self.device)
        embed_model.train()
        classifier.train()
        
        overall_loss = 0.0
        for epoch in range(local_epoch):
            train_loss = 0.0
            for data,target in train_dataloader:
                ## move data to device
                data, target = data.float().to(self.device), target.long().to(self.device)
                
                opt.zero_grad()
                embeddings = embed_model(data)
                prediction = classifier(embeddings)

                loss = criterion(prediction, target)
                loss.backward()
                
                nn.utils.clip_grad_norm_( list(embed_model.parameters())+list(classifier.parameters()), 50 )
                opt.step()
                train_loss += loss.item()*data.size(0)
                    
            train_loss = train_loss/len(self.train_loader.sampler)
            overall_loss += train_loss
            
        overall_loss = overall_loss / local_epoch
        embed_model.to("cpu")
        classifier.to("cpu")
        
        return overall_loss

    def clean_client_noise_embed_learning(self, local_epoch, lr, noise_possible_transition, global_embed_model, global_classifier,
                                          num_class, return_output=False, 
                                          randomize_clean_data= 0.5, drop_noise_input = 0.5,
                                          embed_model=None, classifier=None):

        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier

        ## obtain pseudo label by using the global model
        embed_model.load_state_dict(copy.deepcopy(global_embed_model.state_dict()))
        classifier.load_state_dict(copy.deepcopy(global_classifier.state_dict()))

        opt = self.create_optimizer(list(embed_model.parameters()) + list(classifier.parameters()), 
                                      lr=lr)

        ## transfer model to device
        embed_model.to(self.device)
        classifier.to(self.device)

        dataset = RegularDataset(self.client_config["train_features"], 
                                 self.client_config["train_labels"],
                                 idx_list = list(range(len(self.client_config["train_features"])))
                                )

        overall_loss = 0.0
        for _ in range(local_epoch):
            train_loss = 0.0
            # shuffle the dataset
            train_loader = torch.utils.data.DataLoader(dataset, 
                                                        batch_size=self.client_config["batch_size"], 
                                                        shuffle=True, 
                                                        drop_last=self.client_config['drop_last'])

            raw_mask = np.ones(len(self.client_config["train_features"])) 
            used_label = np.zeros(len(self.client_config["train_features"])) 
            model_confidence = F.softmax(self.pseudo_label, dim=1).detach()
            model_confidence = model_confidence.cpu().detach()

            for data, target, idx in train_loader:
                data = data.float().to(self.device)
                target = target.long().to(self.device)

                opt.zero_grad()
                loss = 0.0

                embed_model.train()
                classifier.train()

                # assign to used label for measurement
                used_label[idx.cpu().numpy()]= target.cpu().numpy()

                distorted_label = target.clone()
                # random distortion of the clean label
                num_to_change = int(target.numel() * randomize_clean_data)
                indices = torch.randperm(target.numel())[:num_to_change]
                # grab the label values from the indices
                to_distort = distorted_label[indices].clone().cpu().numpy()
                for index, label in enumerate(to_distort):
                    # sample from the noise_possible_transition matrix
                    # get the row of the label
                    row = noise_possible_transition[label]
                    # sample from the row
                    new_label = np.random.choice(num_class, p=row)
                    to_distort[index] = new_label

                distorted_label[indices] = torch.from_numpy(to_distort).long().to(self.device)
                # transform into one-hto 
                distorted_label = F.one_hot(distorted_label, num_classes=num_class).float()

                # randomly drop 50% of the distored label as [0,0,0]
                num_mask = int(drop_noise_input * distorted_label.size(0))
                indices = torch.randperm(distorted_label.size(0))[:num_mask]
                distorted_label[indices] = torch.zeros(num_class).to(self.device)

                aug_data, aug_label = create_augmented_data(augmentation_list=['timewarp'],
                                                            sigma=0.1,
                                                            data = data.cpu().detach().numpy(),
                                                            label = target.cpu().detach().numpy()
                                                           )

                ## move aug data to device
                aug_data, aug_label = torch.from_numpy(aug_data).float().to(self.device), torch.from_numpy(aug_label).long().to(self.device)

                embeddings = embed_model(aug_data, distorted_label)

                representation, model_prediction = classifier(embeddings, return_proto=True)
                prediction = model_prediction

                model_confidence[idx,:] = prediction.cpu().detach()

                # cross entropy loss
                criterion = nn.CrossEntropyLoss()

                ce_loss = criterion(prediction, target)
                loss += ce_loss
                #print(ce_loss)

                # entropy loss
                #entropy_loss_weight=0.3
                #softmax_pred = F.softmax(prediction, dim=1)
                #entropy_loss = -torch.mean(torch.sum(F.log_softmax(prediction, dim=1) * softmax_pred, dim=1))
                #print(f"Entropy loss: {entropy_loss.item()}")
                #loss += entropy_loss_weight*entropy_loss

                # Note: this clip_grad_norm is really important)
                nn.utils.clip_grad_norm_( list(embed_model.parameters())+list(classifier.parameters()), 50 )
                loss.backward()
                opt.step()
                train_loss += loss.item()*data.size(0)

            train_loss = train_loss/len(train_loader.sampler)
            overall_loss += train_loss

        overall_loss = overall_loss / local_epoch
        embed_model.to("cpu")
        classifier.to("cpu")

        if return_output:
            return overall_loss, raw_mask, used_label , model_confidence.numpy()
        else:
            return overall_loss  

    def noisy_client_learning(self, local_epoch, lr, num_class,
                              global_embed_model, global_classifier,
                              return_output=False,
                              noisy_loss_weight = 1.0,
                              drop_noise_input=0.5,
                              embed_model=None, classifier=None):

        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier

        ## obtain pseudo label by using the global model
        embed_model.load_state_dict(copy.deepcopy(global_embed_model.state_dict()))
        classifier.load_state_dict(copy.deepcopy(global_classifier.state_dict()))

        opt = self.create_optimizer(list(embed_model.parameters()) + list(classifier.parameters()), 
                                      lr=lr)

        # cross entropy loss
        criterion = nn.CrossEntropyLoss()

        ## transfer model to device
        embed_model.to(self.device)
        classifier.to(self.device)

        dataset = RegularDataset(self.client_config["train_features"], 
                                 self.client_config["train_labels"],
                                 idx_list = list(range(len(self.client_config["train_features"])))
                                )

        overall_loss = 0.0
        for epoch in range(local_epoch):
            train_loss = 0.0

            # shuffle the dataset
            train_loader = torch.utils.data.DataLoader(dataset, 
                                                       batch_size = self.client_config["batch_size"], 
                                                       shuffle = True, 
                                                       drop_last = self.client_config['drop_last'])

            raw_mask = np.zeros(len(self.client_config["train_features"])) 
            used_label = np.zeros(len(self.client_config["train_features"])) 
            model_confidence = F.softmax(self.pseudo_label, dim=1).detach()
            model_confidence = model_confidence.cpu().detach()

            for data, target , data_idx in train_loader:
                data = data.float().to(self.device)
                target = target.long().to(self.device)

                learned_target = self.pseudo_label[data_idx,:].to(self.device)
                learned_target = F.softmax(learned_target, dim=1)
                learned_target = torch.argmax(learned_target, dim=1).detach()   

                opt.zero_grad()
                loss = 0.0

                ## obtain the small lost set
                #with torch.no_grad():
                #    embed_model.eval()
                #    classifier.eval()

                #    one_hot_label = F.one_hot(target, num_classes=num_class).float()

                #    #feat = embed_model(data)
                #    feat = embed_model(data, one_hot_label)
                #    #feat, att = embed_model(data, one_hot_label, return_attention=True)
                #    proto, pred = classifier(feat, return_proto=True)

                #    #softmax_pred = att * F.softmax(pred, dim=1) + (1-att) * one_hot_label
                #    softmax_pred = F.softmax(pred, dim=1)

                #    ## calcualte pseudo label using the model
                #    pseudo_label = torch.argmax(softmax_pred, dim=1)
                #    pseudo_label = pseudo_label.detach()

                #    model_confidence[data_idx,:] = F.softmax(softmax_pred, dim=1).cpu().detach()

                ## create the mask
                ## mark 1 if the predicted label is the same as ground truth label, else 0
                #label_mask = pseudo_label == target
                label_mask = learned_target == target
                raw_mask[data_idx.cpu().numpy()] = label_mask.cpu().numpy().astype(bool)

                ## clean and noisy_Data mask
                clean_data_mask = label_mask.clone()
                noisy_data_mask = ~clean_data_mask

                embed_model.train()
                classifier.train()

                # grab the clean data
                clean_data = data[clean_data_mask]
                clean_label = target[clean_data_mask]
                ## idx of clean_data
                clean_data_idx = data_idx[clean_data_mask.cpu().numpy()]
                noisy_data_idx = data_idx[noisy_data_mask.cpu().numpy()]
                # grab the noisy data
                noisy_data = data[noisy_data_mask]
                noisy_label = target[noisy_data_mask]

                clean_loss = 0.0
                noisy_loss = 0.0
                loss = 0.0

                if len(clean_data) > 0:

                    ## generate augmented data
                    aug_data, aug_label = create_augmented_data(augmentation_list=['timewarp'],
                                                                sigma=0.1,
                                                                data = clean_data.cpu().detach().numpy(),
                                                                label = clean_label.cpu().detach().numpy()
                                                               )

                    ## move aug data to device
                    aug_data, aug_label = torch.from_numpy(aug_data).float().to(self.device), torch.from_numpy(aug_label).long().to(self.device)

                    clean_embeddings = embed_model(aug_data)

                    clean_prediction = classifier(clean_embeddings)
                    # cross entropy loss
                    #ce_loss = F.cross_entropy(clean_prediction, clean_label)
                    ce_loss = criterion(clean_prediction, clean_label)
                    clean_loss += ce_loss

                    # assign to used label for measurement
                    used_label[clean_data_idx.cpu().numpy()] = clean_label.cpu().numpy()

                    loss += clean_loss

                    # Note: this clip_grad_norm is really important)
                    #nn.utils.clip_grad_norm_( list(embed_model.parameters())+list(classifier.parameters()), 50 ) 
                    #loss.backward()
                    #train_loss += loss.item()*data.size(0)

                    #"""
                if len(noisy_data) > 0:

                    ## generate strong augmented data
                    strong_noisy_aug_data, noisy_aug_label = create_augmented_data(augmentation_list=['timewarp'],
                                                                                   sigma=0.1,
                                                                                   data = noisy_data.cpu().detach().numpy(),
                                                                                   label = noisy_label.cpu().detach().numpy(),
                                                                                  )


                    ## move aug data to device
                    noisy_aug_data = torch.from_numpy(strong_noisy_aug_data).float().to(self.device)
                    noisy_aug_label = torch.from_numpy(noisy_aug_label).long().to(self.device)

                    ## choose the corresponding pseudolabel
                    corresponding_pseudo_label = self.pseudo_label[noisy_data_idx,:].to(self.device)
                    softmax_learnable_pseudo = F.softmax(corresponding_pseudo_label, dim=1)
                    int_label = torch.argmax(softmax_learnable_pseudo, dim=1).detach()

                    # transform into one-hot
                    distorted_label = int_label.clone()
                    distorted_label = F.one_hot(distorted_label, num_classes=num_class).float()
                    # randomly drop 50% of the distored label as [0,0,0]
                    num_mask = int(drop_noise_input * distorted_label.size(0))
                    indices = torch.randperm(distorted_label.size(0))[:num_mask]
                    distorted_label[indices] = torch.zeros(num_class).to(self.device)

                    noisy_embeddings = embed_model(noisy_aug_data)

                    noisy_data_prediction = classifier(noisy_embeddings)

                    final_prediction = noisy_data_prediction
                    #final_prediction = att * F.softmax(noisy_data_prediction, dim=1)  + (1-att) * distorted_label

                    #noisy_loss = F.cross_entropy(final_prediction, int_label)
                    noisy_loss = criterion(final_prediction, int_label)

                    loss += noisy_loss_weight * noisy_loss
                    #"""

                # Note: this clip_grad_norm is really important)
                nn.utils.clip_grad_norm_( list(embed_model.parameters())+list(classifier.parameters()), 50 ) 
                if loss > 0.0:
                    loss.backward()
                    train_loss += loss.item()*data.size(0)
                
                opt.step()

            train_loss = train_loss/len(self.train_loader.sampler)
            overall_loss += train_loss

        overall_loss = overall_loss / local_epoch
        embed_model.to("cpu")
        classifier.to("cpu")

        if return_output:
            return overall_loss, raw_mask, used_label, model_confidence.numpy()
        else:
            return overall_loss

    def update_october_mixture_pseudo_embed_model(self, loader, embed_model=None, classifier=None, threshold_confidence=0.0, return_model_confidence=False):

        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier

        # freeze the classification layer of the classifier
        embed_model.to(self.device)
        classifier.to(self.device)

        # get model prediction
        final_prediction = []
        embed_model.eval()
        classifier.eval()

        # learnable pseudolabel information
        updated_local_labels_tmp = F.softmax(self.pseudo_label, dim=1)
        final_prediction = updated_local_labels_tmp.cpu().detach()

        model_confidence = F.softmax(self.pseudo_label, dim=1).detach()
        model_confidence = model_confidence.cpu().detach()

        with torch.no_grad():
            for data, data_label , idx in loader: 
                #aug_data, _ = create_augmented_data(augmentation_list= ['timewarp'],
                #                                    sigma=0.1,
                #                                    data = data.cpu().detach().numpy(),
                #                                    label = data_label.cpu().detach().numpy()
                #                                    )

                #data = torch.from_numpy(aug_data).float().to(self.device)

                data = data.float().to(self.device)
                corresponding_pseudo = updated_local_labels_tmp[idx,:].to(self.device)

                embeddings = embed_model(data,corresponding_pseudo)

                prediction = classifier(embeddings)
                #prediction = att * F.softmax(prediction, dim=1) + (1-att) * corresponding_pseudo

                prediction_normalized = F.softmax(prediction, dim=1)
                prediction_confidence, _ = torch.max(prediction_normalized, dim=1)

                # apply mask based on threshold
                mask = prediction_confidence > threshold_confidence
                idx_true = idx[mask.cpu().numpy()]
                idx_false = idx[~mask.cpu().numpy()]

                # assign the final prediction, if above threshold, use model prediction, else use current pseudo label
                final_prediction[idx_true,:] = prediction_normalized[mask,:].cpu().detach()
                one_hot_label = F.one_hot(data_label.long(), num_classes=self.client_config["n_class"]).float()
                final_prediction[idx_false,:] = one_hot_label[~mask.cpu(),:].cpu().detach()

                model_confidence[idx,:] = prediction_normalized.cpu().detach()

                # get the softmax output
                #prediction = F.softmax(prediction, dim=1)
                #final_prediction.append(prediction.cpu().detach().numpy())
                #final_prediction[idx,:] = F.softmax(prediction, dim=1).cpu().detach()

        #final_prediction = np.concatenate(final_prediction, axis=0)

        # update the real label using prediction
        merged_local_labels = final_prediction.float()

        embed_model.to("cpu")
        classifier.to("cpu")

        if return_model_confidence:
            return merged_local_labels, model_confidence.numpy()
        else:
            return merged_local_labels

    def testing(self, embed_model, classifier):
        ## testing model
        results = test(embed_model, classifier, self.test_loader, loss_fn = nn.CrossEntropyLoss(), device=self.device)
        return results
         

def clf_loss_each_class(embed_model, classifier, dataset, num_class, device: str = "cpu"):
    
    embed_model.eval()
    embed_model.to(device)
    classifier.eval()
    classifier.to(device)
    
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    each_class_loss = np.zeros((num_class,), dtype=np.float32)
    
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(dataset):
            x, y = x.float().to(device), y.long().to(device)
            embeddings = embed_model(x)
            prediction = classifier(embeddings)
            
            loss = criterion(prediction, y)
            
            numpy_label = y.cpu().detach().numpy()
            # sum the loss for each class
            for i in range(num_class):
                each_class_loss[i] += loss[numpy_label == i].sum().item()
    
    embed_model.to("cpu")  # move model back to CPU
    classifier.to("cpu")
    
    return each_class_loss

    
def test(global_embed_model, global_classifier, testloader, num_class=None, get_confusion_matrix=False,
         loss_fn = nn.CrossEntropyLoss(), device: str = "cpu"):
    """Validate the network on the entire test set."""
    criterion = loss_fn
    loss = 0.0
    
    global_embed_model.to(device)
    global_embed_model.eval()
    global_classifier.to(device)
    global_classifier.eval()
    
    y_true = []
    y_pred = []
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            data, labels = x.float().to(device), y.long().to(device)
            embeddings = global_embed_model(data)
            
            prediction = global_classifier(embeddings)
            
            loss += criterion(prediction, labels).item()
            softmax_out = torch.softmax(prediction, dim=1)
            _, predicted = torch.max(softmax_out, 1)
            # appending
            y_pred.extend(predicted.cpu().detach().numpy())
            y_true.extend(labels.cpu().detach().numpy())
    
    loss = loss / len(testloader)
    global_embed_model.to("cpu")  # move model back to CPU
    global_classifier.to("cpu")
    
    # convert tensors to numpy arrays
    y_true = np.array(y_true,dtype=np.int64)
    y_pred = np.array(y_pred,dtype=np.int64)

    # calculate accuracy
    acc = accuracy_score(y_true, y_pred)
    # calculate precision
    precision = precision_score(y_true, y_pred, average='macro')
    # calculate recall
    recall = recall_score(y_true, y_pred, average='macro')
    # calculate F1-score
    f1 = f1_score(y_true, y_pred, average='macro')

    results = {
        "loss": loss,
        "acc":acc,
        "prec":precision,
        "rec":recall,
        "f1":f1,
    }
    
    if get_confusion_matrix:
        if num_class is not None:
            conf_matrix = confusion_matrix(y_true, y_pred, labels= np.arange(num_class))
        else:
            conf_matrix = confusion_matrix(y_true, y_pred)
        return results, conf_matrix
    else:
        return results
