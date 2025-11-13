#!/usr/bin/python
# -*- encoding: utf-8 -*-
from PIL import Image
import numpy as np
from tqdm import tqdm
from datetime import datetime
import argparse
import os.path as osp
import os
import torch
from torch.utils.data import DataLoader
import warnings
from torch.utils.tensorboard import SummaryWriter

from TaskFusion_dataset import Fusion_dataset
from model_TII import BiSeNet
from cityscapes import CityScapes
from loss import OhemCELoss, Fusionloss
from optimizer import Optimizer
import datasets
import utils


from FusionNet import FusionNet
from Unet_Fusion import Unet_Fusion

warnings.filterwarnings('ignore')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#创建tensorboard
current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
log_dir = os.path.join("./runs", current_time)
if os.path.exists(log_dir) is False:
    os.makedirs(log_dir)
writer = SummaryWriter(log_dir)

def parse_args():
    parse = argparse.ArgumentParser()
    return parse.parse_args()

def RGB2YCrCb(input_im):
    im_flat = input_im.transpose(1, 3).transpose(
        1, 2).reshape(-1, 3)  # (nhw,c)
    R = im_flat[:, 0]
    G = im_flat[:, 1]
    B = im_flat[:, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5
    Y = torch.unsqueeze(Y, 1)
    Cr = torch.unsqueeze(Cr, 1)
    Cb = torch.unsqueeze(Cb, 1)
    temp = torch.cat((Y, Cr, Cb), dim=1).cuda()
    out = (
        temp.reshape(
            list(input_im.size())[0],
            list(input_im.size())[2],
            list(input_im.size())[3],
            3,
        )
        .transpose(1, 3)
        .transpose(2, 3)
    )
    return out

def YCrCb2RGB(input_im):
    im_flat = input_im.transpose(1, 3).transpose(1, 2).reshape(-1, 3)
    mat = torch.tensor(
        [[1.0, 1.0, 1.0], [1.403, -0.714, 0.0], [0.0, -0.344, 1.773]]
    ).cuda()
    bias = torch.tensor([0.0 / 255, -0.5, -0.5]).cuda()
    temp = (im_flat + bias).mm(mat).cuda()
    out = (
        temp.reshape(
            list(input_im.size())[0],
            list(input_im.size())[2],
            list(input_im.size())[3],
            3,
        )
        .transpose(1, 3)
        .transpose(2, 3)
    )
    return out


def train_fusion(num=0, args=None):
    num = 0

    # num: control the segmodel 
    lr_start = 0.001
    modelpth = './model'

    fusionmodel = eval('Unet_Fusion')(output=1)
    fusionmodel.to(device)

    optimizer = torch.optim.Adam(fusionmodel.parameters(), lr=lr_start)

    if num>0:
        segmodel = BiSeNet(n_classes=9)
        save_pth = osp.join(modelpth, 'seg_model.pth')
        segmodel.load_state_dict(torch.load(save_pth))
        segmodel.to(device)
        segmodel.eval()

        for p in segmodel.parameters():
            p.requires_grad = False
        print('Load Segmentation Model {} Sucessfully~'.format(save_pth))
    
    train_dataset = Fusion_dataset('train')
    print("the training dataset is length:{}".format(train_dataset.length))

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    train_loader.n_iter = len(train_loader)

    #使用tensorboard监看的图像
    test_dataset = datasets.Fusion_dataset('val', ir_path='./test_imgs/ir', vi_path='./test_imgs/vi')
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    test_loader.n_iter = len(test_loader)

    if num>0:
        score_thres = 0.7
        ignore_idx = 255
        n_min = 8 * 640 * 480 // 8
        criteria_p = OhemCELoss(
            thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
        criteria_16 = OhemCELoss(
            thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
    criteria_fusion = Fusionloss()

    epoch_bar = tqdm(range(args.train_fusion_epochs))
    for epo in epoch_bar:
        fusionmodel.train()
        lr_start = 0.001
        lr_decay = 0.75
        lr_this_epo = lr_start * lr_decay ** (epo - 1)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_this_epo

        for it, (image_vis, image_ir, label, name) in enumerate(train_loader):
            image_vis, image_ir, label = image_vis.to(device), image_ir.to(device), label.to(device)
            image_vis_ycrcb = RGB2YCrCb(image_vis)

            logits = fusionmodel(image_vis_ycrcb, image_ir)

            fusion_ycrcb = torch.cat(
                (logits, image_vis_ycrcb[:, 1:2, :, :],
                 image_vis_ycrcb[:, 2:, :, :]),
                dim=1,
            )

            fusion_image = YCrCb2RGB(fusion_ycrcb) #RGB

            ones = torch.ones_like(fusion_image)
            zeros = torch.zeros_like(fusion_image)
            fusion_image = torch.where(fusion_image > ones, ones, fusion_image)
            fusion_image = torch.where(
                fusion_image < zeros, zeros, fusion_image)
            lb = torch.squeeze(label, 1)
            optimizer.zero_grad()

            # seg loss
            if num>0:
                out, mid = segmodel(fusion_image)
                lossp = criteria_p(out, lb)
                loss2 = criteria_16(mid, lb)
                seg_loss = lossp + 0.1 * loss2

            # fusion loss loss_total, loss_in, loss_ssim, loss_grad
            loss_fusion, loss_in, loss_ssim, loss_grad = criteria_fusion(image_vis_ycrcb, image_ir, logits)
            if num>0:
                loss_total = loss_fusion + (num) * seg_loss
            else:
                loss_total = loss_fusion

            loss_total.backward()
            optimizer.step()

            #使用tensorboard查看loss
            if num > 0:
                loss_seg = seg_loss.item()
            else:
                loss_seg = 0

            global step_fusion
            writer.add_scalars(f"train_fusion_loss_{current_time}",
                               {"total": loss_total, "in": loss_in, "ssim": loss_ssim, "grad": loss_grad, "seg": loss_seg},
                               step_fusion)
            step_fusion += 1

        ##使用tensorboard查看图像
        fusionmodel.eval()
        with torch.no_grad():
            for it, (img_vis, img_ir, name) in enumerate(test_loader):
                img_vis, img_ir = img_vis.to(device), img_ir.to(device)
                vi_Y, vi_Cb, vi_Cr = utils.RGB2YCrCb(img_vis)
                vi_Y, vi_Cb, vi_Cr = vi_Y.to(device), vi_Cb.to(device), vi_Cr.to(device)

                fused_img = fusionmodel(vi_Y, img_ir)
                fused_img = utils.YCbCr2RGB(fused_img, vi_Cb, vi_Cr)
                writer.add_image(f'Fusion Image {epo} {current_time}', fused_img, it, dataformats='NCHW')

    fusion_model_file = os.path.join(modelpth, 'fusion_model.pth')
    torch.save(fusionmodel.state_dict(), fusion_model_file)

    print("Fusion Model Save to: {}".format(fusion_model_file))

def run_fusion(i=None, type='train'):
    fusion_model_path = './model/fusion_model.pth'
    fused_dir = os.path.join('/media/vipl/4010525510525250/yy/datasets/MSRS_SeAFusion/Fusion', type, 'MSRS')
    os.makedirs(fused_dir, mode=0o777, exist_ok=True)

    # fusionmodel = eval('FusionNet')(output=1)
    fusionmodel = eval('Unet_Fusion')(output=1)
    fusionmodel.to(device)

    fusionmodel.eval()

    fusionmodel.load_state_dict(torch.load(fusion_model_path))
    print('load fusion model successful!')
    test_dataset = Fusion_dataset(type)
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    test_loader.n_iter = len(test_loader)
    test_bar = tqdm(test_loader)

    with torch.no_grad():
        for it, (images_vis, images_ir, labels, name) in enumerate(test_bar):
            images_vis, images_ir, labels = images_vis.to(device), images_ir.to(device), labels.to(device)

            images_vis_ycrcb = RGB2YCrCb(images_vis)
            logits = fusionmodel(images_vis_ycrcb, images_ir)

            fusion_ycrcb = torch.cat(
                (logits, images_vis_ycrcb[:, 1:2, :,
                 :], images_vis_ycrcb[:, 2:, :, :]),
                dim=1,
            )
            fusion_image = YCrCb2RGB(fusion_ycrcb)

            ones = torch.ones_like(fusion_image)
            zeros = torch.zeros_like(fusion_image)
            fusion_image = torch.where(fusion_image > ones, ones, fusion_image)
            fusion_image = torch.where(
                fusion_image < zeros, zeros, fusion_image)
            fused_image = fusion_image.cpu().numpy()
            fused_image = fused_image.transpose((0, 2, 3, 1))
            fused_image = (fused_image - np.min(fused_image)) / (
                np.max(fused_image) - np.min(fused_image)
            )
            fused_image = np.uint8(255.0 * fused_image)

            for k in range(len(name)):
                image = fused_image[k, :, :, :]
                image = image.squeeze()
                image = Image.fromarray(image)
                save_path = os.path.join(fused_dir, name[k])
                image.save(save_path)
                test_bar.set_description('Fusion {0} Successfully!'.format(name[k]))
def train_seg(i=0, args=None):
    load_path = './model/seg_model.pth'
    modelpth = './model'
    os.makedirs(modelpth, mode=0o777, exist_ok=True)

    # dataset
    n_classes = 9
    n_img_per_gpu = args.batch_size
    n_workers = 4
    cropsize = [640, 480]
    ds = CityScapes('/media/vipl/4010525510525250/yy/datasets/MSRS_SeAFusion/', cropsize=cropsize, mode='train')
    dl = DataLoader(
        ds,
        batch_size=n_img_per_gpu,
        shuffle=False,
        num_workers=n_workers,
        pin_memory=True,
        drop_last=True,
    )

    # model
    ignore_idx = 255
    net = BiSeNet(n_classes=n_classes)
    if i>0:
        net.load_state_dict(torch.load(load_path))
    net.to(device)
    net.train()
    print('Load Pre-trained Segmentation Model:{}!'.format(load_path))

    score_thres = 0.7
    n_min = n_img_per_gpu * cropsize[0] * cropsize[1] // 16
    criteria_p = OhemCELoss(
        thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
    criteria_16 = OhemCELoss(
        thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)

    # optimizer
    momentum = 0.9
    weight_decay = 5e-4
    lr_start = 1e-2
    max_iter = 80000
    power = 0.9
    warmup_steps = 1000
    warmup_start_lr = 1e-5
    it_start = i*20000
    iter_nums=args.train_seg_epochs

    optim = Optimizer(
        model=net,
        lr0=lr_start,
        momentum=momentum,
        wd=weight_decay,
        warmup_steps=warmup_steps,
        warmup_start_lr=warmup_start_lr,
        max_iter=max_iter,
        power=power,
        it=it_start,
    )

    # train loop
    diter = iter(dl)
    epoch = 0
    for it in range(iter_nums):
        try:
            im, lb, _ = next(diter)
            if not im.size()[0] == n_img_per_gpu:
                raise StopIteration
        except StopIteration:
            epoch += 1
            # sampler.set_epoch(epoch)
            diter = iter(dl)
            im, lb, _ = next(diter)
        im, lb = im.to(device), lb.to(device)
        lb = torch.squeeze(lb, 1)

        optim.zero_grad()
        out, mid = net(im)
        lossp = criteria_p(out, lb)
        loss2 = criteria_16(mid, lb)
        loss = lossp + 0.75 * loss2

        loss.backward()
        optim.step()

        global step_seg
        writer.add_scalars(f"train_seg_loss_{current_time}", {"total": loss, "lossp": lossp, "loss2": loss2}, step_seg)
        step_seg += 1

    # dump the final model
    save_pth = osp.join(modelpth, 'seg_model.pth')
    net.cpu()
    state = net.module.state_dict() if hasattr(net, 'module') else net.state_dict()
    torch.save(state, save_pth)
    print('Segmentation Model is saved to: {}'.format(save_pth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train with pytorch')
    parser.add_argument('--model_name', '-M', type=str, default='SeAFusion')
    parser.add_argument('--batch_size', '-B', type=int, default=4)
    parser.add_argument('--gpu', '-G', type=int, default=0)
    parser.add_argument('--num_workers', '-j', type=int, default=16)
    parser.add_argument("--train_fusion_epochs", type=int, default=10)
    parser.add_argument("--train_seg_epochs", type=int , default=20000)
    args = parser.parse_args()

    step_fusion = 0
    step_seg = 0

    for i in range(1):

        train_fusion(i, args)
        print("|{0} Train Fusion Model Sucessfully~!".format(i + 1))

        # run_fusion(i, 'train')
        # print("|{0} Fusion Image Sucessfully~!".format(i + 1))
        #
        # train_seg(i, args)
        # print("|{0} Train Segmentation Model Sucessfully~!".format(i + 1))
        # print("\n")

    print("training Done!")
    writer.close()
