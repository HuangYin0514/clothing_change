import torch
import torch.nn as nn
import torch.optim as optim
from loss import CrossEntropyLabelSmooth


class Build_Clothe_BASE:

    def __init__(self, config, *args, **kwargs):
        super(Build_Clothe_BASE, self).__init__()
        self.build(config, *args, **kwargs)

    def build(self, config, num_clothe_pids, pid2clothes, device):
        self.clothe_classifier = Clothe_Classifier(num_clothe_pids).to(device)

        model_params_group = [
            {
                "params": self.clothe_classifier.parameters(),
                "lr": config.OPTIMIZER.LEARNING_RATE,
                "weight_decay": 5e-4,
                "momentum": 0.9,
            }
        ]
        self.optimizer = optim.Adam(model_params_group)

        self.pid2clothes = torch.from_numpy(pid2clothes).to(device)

        self.criterion_ce = nn.CrossEntropyLoss().to(device)
        self.criterion_ce_ls = CrossEntropyLabelSmooth(num_classes=num_clothe_pids, epsilon=0.1, use_gpu=torch.cuda.is_available())


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif classname.find("Conv") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("BatchNorm") != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("InstanceNorm") != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


class BN_Neck(nn.Module):

    def __init__(self, c_dim):
        super(BN_Neck, self).__init__()

        self.bn_neck = nn.BatchNorm1d(c_dim)
        self.bn_neck.bias.requires_grad_(False)  # no shift
        self.bn_neck.apply(weights_init_kaiming)

    def forward(self, feat):
        bn_feat = self.bn_neck(feat)
        return bn_feat


class Linear_Classifier(nn.Module):

    def __init__(self, c_dim, pid_num):
        super(Linear_Classifier, self).__init__()
        self.pid_num = pid_num

        self.classifier = nn.Linear(c_dim, self.pid_num, bias=False)
        self.classifier.apply(weights_init_classifier)

    def forward(self, feat):
        cls_score = self.classifier(feat)
        return cls_score


class Clothe_Classifier(nn.Module):
    def __init__(self, pid_num):
        super(Clothe_Classifier, self).__init__()

        self.GLOBAL_DIM = 2048
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_bn_neck = BN_Neck(self.GLOBAL_DIM)
        self.global_classifier = Linear_Classifier(self.GLOBAL_DIM, pid_num)

    def forward(self, feat_map):
        B, C, H, W = feat_map.shape
        feat = self.global_pool(feat_map).view(B, self.GLOBAL_DIM)
        bn_feat = self.global_bn_neck(feat)
        cls_score = self.global_classifier(bn_feat)
        return cls_score
