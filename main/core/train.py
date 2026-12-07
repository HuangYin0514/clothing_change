import torch
import util
from tqdm import tqdm


def train(config, reid_net, train_loader, criterion, optimizer, scheduler, clothe_base, device, epoch, logger, accelerator, *args, **kwargs):
    scheduler.step(epoch)

    reid_net.train()
    clothe_base.clothe_classifier.train()

    meter = util.MultiItemAverageMeter()
    for epoch, data in enumerate(tqdm(train_loader)):
        img, pid, camid, clotheid = data

        if config.MODEL.MODULE == "Lucky":
            B, C, H, W = img.size()
            total_loss = 0

            outputs = reid_net(img)

            # ------------- 衣服分类器 -----------------------
            clothe_cls_score = clothe_base.clothe_classifier(outputs["res4_featmap"].detach())
            clothe_loss = clothe_base.criterion_ce(clothe_cls_score, clotheid)
            meter.update({"clothe_loss": clothe_loss.item()})
            clothe_base.optimizer.zero_grad()
            clothe_loss.backward()
            clothe_base.optimizer.step()

            # ------------- Global -----------------------
            clothe_cls_score = clothe_base.clothe_classifier(outputs["res4_featmap"])
            clothe_loss = clothe_base.criterion_ce(clothe_cls_score, clotheid)
            meter.update({"clothe_loss": clothe_loss.item()})
            total_loss += clothe_loss

            global_feat = reid_net.module.global_pool(outputs["res4_featmap"]).view(B, -1)
            global_bn_feat = reid_net.module.global_bn_neck(global_feat)
            global_cls_score = reid_net.module.global_classifier(global_bn_feat)
            global_id_loss = criterion.ce_ls(global_cls_score, pid)
            meter.update({"global_id_loss": global_id_loss.item()})
            total_loss += global_id_loss
            global_tri_loss = criterion.tri(global_feat, pid)
            meter.update({"global_tri_loss": global_tri_loss.item()})
            total_loss += global_tri_loss

            optimizer.zero_grad()
            accelerator.backward(total_loss)
            optimizer.step()

    return meter
