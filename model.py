import torch
import torch.nn as nn
import copy
import torch.nn.functional as F

#########################
# Weight initialization #
#########################
def init_weights(model, init_type, init_gain):
    """Initialize network weights.

    Args:
        model (torch.nn.Module): network to be initialized
        init_type (string): the name of an initialization method: normal | xavier | xavier_uniform | kaiming | orthogonal | none
        init_gain (float): scaling factor for normal, xavier and orthogonal

    Returns:
        model (torch.nn.Module): initialized model with `init_type` and `init_gain`
    """
    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if classname.find('BatchNorm2d') != -1:
            if hasattr(m, 'weight') and m.weight is not None:
                torch.nn.init.normal_(m.weight.data, mean=1.0, std=init_gain)
            if hasattr(m, 'bias') and m.bias is not None:
                torch.nn.init.constant_(m.bias.data, 0.0)
        elif hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                torch.nn.init.normal_(m.weight.data, mean=0.0, std=init_gain)
            elif init_type == 'xavier':
                torch.nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'xavier_uniform':
                torch.nn.init.xavier_uniform_(m.weight.data, gain=1.0)
            elif init_type == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                torch.nn.init.orthogonal_(m.weight.data, gain=init_gain)
            elif init_type == 'none':  # uses pytorch's default init method
                m.reset_parameters()
            else:
                raise NotImplementedError(f'[ERROR] Initialization method {init_type} is not implemented!')
            if hasattr(m, 'bias') and m.bias is not None:
                torch.nn.init.constant_(m.bias.data, 0.0)
    model.apply(init_func)
    
class HARCNN(nn.Module):
    # this model require (batch, 1, seq_len, channel)
    def __init__(self, conv_kernel_size= (9,1), downsample=(2,2), channel_first=True):
        super(HARCNN, self).__init__()
        self.channel_first = channel_first
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=conv_kernel_size),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=conv_kernel_size),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size = downsample )
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=conv_kernel_size),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size = downsample )
        )
        
        # For dropout, bayesian uncertainty training
        self.dropout = nn.Dropout(p=0.3)
    
    def forward(self, x_in, return_dropout_out=False):
        if self.channel_first:
            # transpose (batch, channel, seq_len) to (batch, seq_len, channel)
            input_x = x_in.permute(0, 2, 1)
        else:
            input_x = x_in
        # add channel dimension
        input_x = input_x.unsqueeze(1)
        x = self.conv1(input_x)
        x = self.conv2(x)
        x = self.conv3(x)
        feature = torch.flatten(x, 1)
        
        if return_dropout_out:
            drop_out = self.dropout(x)
            drop_out = torch.flatten(drop_out, 1)
            return drop_out, feature
        
        return feature

class ClassifierLayer(nn.Module):
    def __init__(self, embed_len, number_class, head_out=512):
        super(ClassifierLayer, self).__init__()
        self.number_class = number_class
        
        self.heads = nn.Linear(embed_len,head_out)
        
        self.linear = nn.Linear(head_out, number_class)

    def forward(self, x, return_head_out=False, return_proto=False):
        y = self.heads(x)
        proto = F.relu(y)
        out = self.linear(proto)
        if return_head_out:
            return y, out
        elif return_proto:
            return proto, out
        else:
            return out

class SemanticModule(nn.Module):
    """Basic module that accepts a feature-encoding and a noisy label vector, and
    combines the two to form a prediction"""

    def __init__(self, feature_encoder, num_classes, data_flatten_size, label_encoding_size=128, feature_encoder_size=128, dropout_rate = 0.2):
        super(SemanticModule, self).__init__()
        self.num_classes = num_classes
        self.feature_encoder = nn.Sequential(
            copy.deepcopy(feature_encoder),
            #nn.Dropout(p=dropout_rate, inplace=False),
        )
        
        self.label_projector = nn.Sequential(
            nn.Linear(num_classes, label_encoding_size),
            #nn.Dropout(p=dropout_rate, inplace=False),
        )
        
        attention_size = num_classes + data_flatten_size
        self.attention_data = nn.Linear(attention_size, 1)

    def forward(self, encoding, labels=None, return_attention=False):
        if labels is None:
            labels = torch.zeros(encoding.size(0), self.num_classes).to(encoding.device)
            
        feature_embedding = self.feature_encoder(encoding)
        out = feature_embedding
        
        label_embedding = self.label_projector(labels)
        out = torch.cat((feature_embedding, label_embedding), dim=1)
        
        if return_attention:
            flatten_x = torch.flatten(encoding, 1)
            concat_x = torch.cat((flatten_x, labels),1)
            attention_weight = F.sigmoid(self.attention_data(concat_x))
            
            return out, attention_weight
        
        return out