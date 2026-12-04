import os
import copy
import numpy as np
import torch

from collections import OrderedDict


def avg_meter():
    return {
        "train_loss": [],
        "test_loss": [],
        "acc": [],
        "prec": [],
        "rec": [],
        "f1": [],
        "global_acc"  : [],
        "global_prec" : [],
        "global_rec"  : [],
        "global_f1"   : []
    }
    
def sigmoid_rampup(current, begin, end):
    """Exponential rampup from https://arxiv.org/abs/1610.02242"""
    current = np.clip(current, begin, end)
    phase = 1.0 - (current-begin) / (end-begin)
    return float(np.exp(-5.0 * phase * phase))


def get_current_consistency_weight(rnd, begin, end):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return sigmoid_rampup(rnd, begin, end)
                
def mkdirs(dirpath):
    try:
        os.makedirs(dirpath)
    except Exception as _:
        pass
      

def model_dist(w_1, w_2):
  assert w_1.keys() == w_2.keys(), "Error: cannot compute distance between dict with different keys"
  dist_total = torch.zeros(1).float()
  for key in w_1.keys():
    if "int" in str(w_1[key].dtype):
        continue
    dist = torch.norm(w_1[key] - w_2[key])
    dist_total += dist.cpu()
  return dist_total.cpu().item()

def average_model(global_model, client_models, coefficients, device):
    # federated averaging
    print(f"Aggregate updated weights from {len(client_models)} clients")

    averaged_weights = OrderedDict()
    for idx, client_model in enumerate(client_models):
      if device=='cuda':
        local_weights = copy.deepcopy(client_model.state_dict())           
      else:
        local_weights = copy.deepcopy(client_model.state_dict())
                  
      for key in client_model.state_dict().keys():
        if idx == 0:
          averaged_weights[key] = coefficients[idx] * local_weights[key]
        else:
          averaged_weights[key] += coefficients[idx] * local_weights[key]
                
    global_model.load_state_dict(averaged_weights)
    return global_model
