# 在所有import之前添加
import matplotlib

matplotlib.use('Agg')

import sys
import os
import time
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from tensorboardX import SummaryWriter

sys.path.append('.')
from tools import builder
from utils.logger import *
from utils.AverageMeter import AverageMeter
from datasets.PairDataset import PairDataset
from utils.misc import *



# ==== 新增LossTracker类 ====
class LossTracker:
    def __init__(self):
        self.train_loss = []
        self.epochs = []
        self.task_losses = {
            'reconstruction': [],
            'denoising': [],
            'registration': []
        }

    def update(self, train_loss, epoch, task_losses=None):
        self.train_loss.append(train_loss)
        self.epochs.append(epoch)

        if task_losses:
            for task in task_losses:
                self.task_losses[task].append(task_losses[task])

    def plot_loss(self, save_path):
        # 绘制总训练损失
        plt.figure(figsize=(10, 6))
        plt.plot(self.epochs, self.train_loss, 'b-', label='Total Train Loss')

        # 标记最佳训练点
        if self.train_loss:  # 确保列表不为空
            best_idx = np.argmin(self.train_loss)
            plt.plot(self.epochs[best_idx], self.train_loss[best_idx], 'ro',
                     label=f'Best Train: {self.train_loss[best_idx]:.4f}')

        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_path, 'total_loss_curve.png'), dpi=300)
        plt.close()

        # 绘制各任务损失（如果记录了任务损失）
        if any(len(lst) > 0 for lst in self.task_losses.values()):
            plt.figure(figsize=(10, 6))
            for task, losses in self.task_losses.items():
                if len(losses) == len(self.epochs):  # 确保长度匹配
                    plt.plot(self.epochs, losses, label=f'{task} Loss')

            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Task-wise Training Loss')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(save_path, 'task_loss_curve.png'), dpi=300)
            plt.close()


class Loss_Metric:
    def __init__(self, loss=0):
        if type(loss).__name__ == 'dict':
            self.loss = loss['loss']
        else:
            self.loss = loss

    def better_than(self, other):
        if self.loss < other.loss:
            return True
        else:
            return False

    def state_dict(self):
        _dict = dict()
        _dict['loss'] = self.loss
        return _dict


def y_flip(pointcloud1):
    angles = [0, 0, math.pi]
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(angles[0]), -np.sin(angles[0])],
                   [0, np.sin(angles[0]), np.cos(angles[0])]])
    Ry = np.array([[np.cos(angles[1]), 0, np.sin(angles[1])],
                   [0, 1, 0],
                   [-np.sin(angles[1]), 0, np.cos(angles[1])]])
    Rz = np.array([[np.cos(angles[2]), -np.sin(angles[2]), 0],
                   [np.sin(angles[2]), np.cos(angles[2]), 0],
                   [0, 0, 1]])
    R = np.dot(Rz, np.dot(Ry, Rx))
    pointcloud1 = np.dot(pointcloud1, R)
    return pointcloud1


def run_net(args, config, train_writer=None, val_writer=None):
    # 在开头获取设备信息
    device = torch.device("cuda" if args.use_gpu else "cpu")
    num_gpus = torch.cuda.device_count()

    logger = get_logger(args.log_name)
    # 初始化损失跟踪器 - 只跟踪训练损失
    loss_tracker = LossTracker()
    best_train_loss = float('inf')  # 用于跟踪最佳训练损失

    # 创建保存目录
    os.makedirs(os.path.join(args.experiment_path, 'checkpoints'), exist_ok=True)

    # build dataset
    domains = ['modelnet', 'shapenet', 'scannet', 'scanobjectnn']
    source_domains = domains.copy()
    source_domains.remove(config.target_domain)
    tasks = ['reconstruction', 'denoising', 'registration']
    train_domains = {'data': [], 'dataset': [], 'task': []}
    test_domains = {'data': [], 'dataset': [], 'task': []}

    effective_batch_size = config.total_bs * num_gpus

    for domain in domains:
        if domain == config.target_domain:
            # 测试集构建
            test_dataset_recon = PairDataset(config.dataset.test.others, domain, 'reconstruction', 'test')
            test_dataloader_recon = torch.utils.data.DataLoader(test_dataset_recon, batch_size=effective_batch_size,
                                                                shuffle=False,
                                                                drop_last=False,
                                                                num_workers=int(args.num_workers),
                                                                worker_init_fn=worker_init_fn)
            test_domains['data'].append([test_dataset_recon, test_dataloader_recon])
            test_domains['dataset'].append(domain)
            test_domains['task'].append('reconstruction')

            test_dataset_denoi = PairDataset(config.dataset.test.others, domain, 'denoising', 'test')
            test_dataloader_denoi = torch.utils.data.DataLoader(test_dataset_denoi, batch_size=effective_batch_size,
                                                                shuffle=False,
                                                                drop_last=False,
                                                                num_workers=int(args.num_workers),
                                                                worker_init_fn=worker_init_fn)
            test_domains['data'].append([test_dataset_denoi, test_dataloader_denoi])
            test_domains['dataset'].append(domain)
            test_domains['task'].append('denoising')

            test_dataset_regis = PairDataset(config.dataset.test.others, domain, 'registration', 'test')
            test_dataloader_regis = torch.utils.data.DataLoader(test_dataset_regis, batch_size=effective_batch_size,
                                                                shuffle=False,
                                                                drop_last=False,
                                                                num_workers=int(args.num_workers),
                                                                worker_init_fn=worker_init_fn)
            test_domains['data'].append([test_dataset_regis, test_dataloader_regis])
            test_domains['dataset'].append(domain)
            test_domains['task'].append('registration')
        else:
            # 训练集构建
            train_dataset_recon = PairDataset(config.dataset.train.others, domain, 'reconstruction', 'train')
            train_dataloader_recon = torch.utils.data.DataLoader(train_dataset_recon, batch_size=effective_batch_size,
                                                                 shuffle=True,
                                                                 drop_last=True,
                                                                 num_workers=int(args.num_workers),
                                                                 worker_init_fn=worker_init_fn)
            train_domains['data'].append([train_dataset_recon, train_dataloader_recon])
            train_domains['dataset'].append(domain)
            train_domains['task'].append('reconstruction')

            train_dataset_denoi = PairDataset(config.dataset.train.others, domain, 'denoising', 'train')
            train_dataloader_denoi = torch.utils.data.DataLoader(train_dataset_denoi, batch_size=effective_batch_size,
                                                                 shuffle=True,
                                                                 drop_last=True,
                                                                 num_workers=int(args.num_workers),
                                                                 worker_init_fn=worker_init_fn)
            train_domains['data'].append([train_dataset_denoi, train_dataloader_denoi])
            train_domains['dataset'].append(domain)
            train_domains['task'].append('denoising')

            train_dataset_regis = PairDataset(config.dataset.train.others, domain, 'registration', 'train')
            train_dataloader_regis = torch.utils.data.DataLoader(train_dataset_regis, batch_size=effective_batch_size,
                                                                 shuffle=True,
                                                                 drop_last=True,
                                                                 num_workers=int(args.num_workers),
                                                                 worker_init_fn=worker_init_fn)
            train_domains['data'].append([train_dataset_regis, train_dataloader_regis])
            train_domains['dataset'].append(domain)
            train_domains['task'].append('registration')

    print('Merging source domains...')
    recon_source_dataset = None
    denoi_source_dataset = None
    regis_source_dataset = None

    for idx, [train_dataset, train_dataloader] in enumerate(train_domains['data']):
        train_dataset_name = train_domains['dataset'][idx]
        train_task = train_domains['task'][idx]
        if train_task == 'reconstruction':
            if recon_source_dataset is None:
                recon_source_dataset = train_dataset
            else:
                recon_source_dataset = torch.utils.data.ConcatDataset([recon_source_dataset, train_dataset])
        elif train_task == 'denoising':
            if denoi_source_dataset is None:
                denoi_source_dataset = train_dataset
            else:
                denoi_source_dataset = torch.utils.data.ConcatDataset([denoi_source_dataset, train_dataset])
        elif train_task == 'registration':
            if regis_source_dataset is None:
                regis_source_dataset = train_dataset
            else:
                regis_source_dataset = torch.utils.data.ConcatDataset([regis_source_dataset, train_dataset])

    recon_source_dataloader = torch.utils.data.DataLoader(recon_source_dataset, batch_size=effective_batch_size,
                                                          shuffle=True,
                                                          drop_last=True,
                                                          num_workers=int(args.num_workers),
                                                          worker_init_fn=worker_init_fn)
    denoi_source_dataloader = torch.utils.data.DataLoader(denoi_source_dataset, batch_size=effective_batch_size,
                                                          shuffle=True,
                                                          drop_last=True,
                                                          num_workers=int(args.num_workers),
                                                          worker_init_fn=worker_init_fn)
    regis_source_dataloader = torch.utils.data.DataLoader(regis_source_dataset, batch_size=effective_batch_size,
                                                          shuffle=True,
                                                          drop_last=True,
                                                          num_workers=int(args.num_workers),
                                                          worker_init_fn=worker_init_fn)
    sources_dataloaders = [{'dataloader': recon_source_dataloader, 'task': 'reconstruction'},
                           {'dataloader': denoi_source_dataloader, 'task': 'denoising'},
                           {'dataloader': regis_source_dataloader, 'task': 'registration'}]

    # build model
    base_model = builder.model_builder(config.model)
    if args.use_gpu:
        base_model.to(args.local_rank)

    # parameter setting
    start_epoch = 0
    best_metrics = Loss_Metric(100000.)
    metrics = Loss_Metric(0.)

    # resume ckpts
    if args.resume:
        start_epoch, best_metric = builder.resume_model(base_model, args, logger=logger)
        best_metrics = Loss_Metric(best_metric)
    elif args.start_ckpts is not None:
        builder.load_model(base_model, args.start_ckpts, logger=logger)

    print_log('Using Data parallel ...', logger=logger)
    # base_model = nn.DataParallel(base_model)
    base_model = nn.DataParallel(base_model).to(device)

    optimizer, scheduler = builder.build_opti_sche(base_model, config)

    if args.resume:
        builder.resume_optimizer(optimizer, args, logger=logger)

    config.step_per_update = 4 * num_gpus  # 根据GPU数量调整
    # training
    base_model.zero_grad()
    # scaler = torch.cuda.amp.GradScaler()

    for epoch in range(start_epoch, config.max_epoch + 1):
        base_model.train()

        epoch_start_time = time.time()
        batch_start_time = time.time()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter(['Loss'])

        # 用于记录每个任务的损失
        task_losses = {
            'reconstruction': AverageMeter(['Reconstruction Loss']),
            'denoising': AverageMeter(['Denoising Loss']),
            'registration': AverageMeter(['Registration Loss'])
        }

        num_iter = 0
        find_other_datasets = True  # True for ours, False for PIC
        copy_target = False  # True for baseline

        base_model.train()  # set model to training mode

        for train_dataloader_dict in sources_dataloaders:
            train_dataloader = train_dataloader_dict['dataloader']
            task = train_dataloader_dict['task']
            print_log(f'Training model in {task} task...', logger=logger)

            n_batches = len(train_dataloader)
            for idx, (pointset1_pc, target1, rotation1, dataset_name) in enumerate(train_dataloader):
                num_iter += 1
                n_itr = epoch * n_batches + idx
                if copy_target:
                    pointset2_pc = target1.clone()
                    target2 = target1.clone()
                else:
                    # random create pair
                    datasets_choice = [source_domains.copy()] * config.total_bs
                    pointset2_pc = torch.empty_like(pointset1_pc)
                    target2 = torch.empty_like(target1)
                    rotation2 = torch.empty_like(rotation1)
                    for b in range(config.total_bs):
                        if find_other_datasets:
                            datasets_choice_b = datasets_choice[b].copy()
                            datasets_choice_b.remove(dataset_name[b])
                        else:
                            datasets_choice_b = [dataset_name[b]]
                        dataset2_name = random.choice(datasets_choice_b)
                        # get the prompt sample
                        for i in range(len(train_domains['task'])):
                            if train_domains['task'][i] == task and train_domains['dataset'][i] == dataset2_name:
                                train_dataset2 = train_domains['data'][i][0]
                                pointset2_idx = random.randint(0, len(train_dataset2) - 1)
                                pointset2_pc[b], target2[b], rotation2[b], _ = train_dataset2[pointset2_idx]
                                if task == 'registration':
                                    pointset2_origin = torch.clone(target2[b])
                                    pointset2_origin = torch.from_numpy(y_flip(pointset2_origin)).float()
                                    pointset2_pc[b] = torch.matmul(pointset2_origin,
                                                                   rotation1[b])  # align rotation with pointset1

                data_time.update(time.time() - batch_start_time)

                pointset1_pc = pointset1_pc.to(device, non_blocking=True)
                pointset2_pc = pointset2_pc.to(device, non_blocking=True)

                target1 = target1.to(device, non_blocking=True)
                target2 = target2.to(device, non_blocking=True)


                _, _, loss = base_model(pointset1_pc, pointset2_pc, target1, target2)

                # 确保梯度缓冲区清零
                base_model.zero_grad()

                # forward
                if num_iter == config.step_per_update:
                    num_iter = 0
                    optimizer.step()
                    base_model.zero_grad()

                # ===== 修改1：处理多任务损失 =====
                if isinstance(loss, torch.Tensor) and loss.numel() > 1:
                    # 分离各任务损失
                    recon_loss = loss[0]  # 重建任务
                    denoise_loss = loss[1]  # 去噪任务
                    reg_loss = loss[2]  # 配准任务

                    # 计算总损失（平均或加权）
                    total_loss = loss.mean()  # 平均策略
                    # total_loss = 0.4*recon_loss + 0.3*denoise_loss + 0.3*reg_loss  # 加权策略
                else:
                    total_loss = loss
                    recon_loss = denoise_loss = reg_loss = loss

                # ===== 修改2：反向传播 =====
                total_loss.backward()

                # ===== 修改3：记录损失 =====
                # 记录总损失
                losses.update([total_loss.item() * 1000])

                # 记录各任务损失
                task_losses['reconstruction'].update([recon_loss.item() * 1000])
                task_losses['denoising'].update([denoise_loss.item() * 1000])
                task_losses['registration'].update([reg_loss.item() * 1000])

                # forward
                if num_iter % config.step_per_update == 0:
                    optimizer.step()
                    base_model.zero_grad()  # 清除梯度
                    num_iter = 0

                # ===== 修改4：TensorBoard记录 =====
                if train_writer is not None:
                    # 修改前（错误）：
                    # train_writer.add_scalar('Loss/Batch/Loss', loss.item(), n_itr)

                    # 修改后：
                    train_writer.add_scalar('Loss/Batch/Total_Loss', total_loss.item(), n_itr)
                    train_writer.add_scalar('Loss/Batch/Reconstruction_Loss', recon_loss.item(), n_itr)
                    train_writer.add_scalar('Loss/Batch/Denoising_Loss', denoise_loss.item(), n_itr)
                    train_writer.add_scalar('Loss/Batch/Registration_Loss', reg_loss.item(), n_itr)
                    train_writer.add_scalar('Loss/Batch/LR', optimizer.param_groups[0]['lr'], n_itr)



                batch_time.update(time.time() - batch_start_time)
                batch_start_time = time.time()

                if idx % 20 == 0:
                    print_log(
                        '[Epoch %d/%d][Batch %d/%d] BatchTime = %.3f (s) DataTime = %.3f (s) Losses = %s lr = %.6f' %
                        (epoch, config.max_epoch, idx + 1, n_batches, batch_time.val(), data_time.val(),
                         ['%.4f' % l for l in losses.val()], optimizer.param_groups[0]['lr']), logger=logger)

        if isinstance(scheduler, list):
            for item in scheduler:
                item.step(epoch)
        else:
            scheduler.step(epoch)
        epoch_end_time = time.time()

        if train_writer is not None:
            train_writer.add_scalar('Loss/Epoch/Loss', losses.avg(0), epoch)
            # 记录任务特定损失
            train_writer.add_scalar('Loss/Epoch/Reconstruction_Loss', task_losses['reconstruction'].avg(0), epoch)
            train_writer.add_scalar('Loss/Epoch/Denoising_Loss', task_losses['denoising'].avg(0), epoch)
            train_writer.add_scalar('Loss/Epoch/Registration_Loss', task_losses['registration'].avg(0), epoch)

        # 准备任务损失数据用于更新跟踪器
        task_loss_dict = {
            'reconstruction': task_losses['reconstruction'].avg(0),
            'denoising': task_losses['denoising'].avg(0),
            'registration': task_losses['registration'].avg(0)
        }

        print_log(
            '[Training] EPOCH: %d EpochTime = %.3f (s) Total Loss = %.4f | Reconstruction: %.4f | Denoising: %.4f | Registration: %.4f | lr = %.6f' %
            (epoch, epoch_end_time - epoch_start_time, losses.avg(0),
             task_loss_dict['reconstruction'], task_loss_dict['denoising'], task_loss_dict['registration'],
             optimizer.param_groups[0]['lr']), logger=logger)

        # 更新损失跟踪器
        loss_tracker.update(losses.avg(0), epoch, task_loss_dict)

        # ==== 保存逻辑 ====
        # 保存常规检查点（每个epoch）
        if True:
            # 原始格式保存
            builder.save_checkpoint(
                base_model, optimizer, epoch,
                Loss_Metric(losses.avg(0)),
                Loss_Metric(best_train_loss),
                'ckpt-last',
                args, logger=logger
            )

            # 新增标准格式保存
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': base_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': losses.avg(0),
                'task_losses': task_loss_dict,
                'config': config.__dict__,
                'args': args.__dict__
            }
            torch.save(
                checkpoint,
                os.path.join(args.experiment_path, 'checkpoints', f'model_epoch_{epoch}.pth')
            )

        # 保存最佳模型
        if losses.avg(0) < best_train_loss:
            best_train_loss = losses.avg(0)

            # 原始格式保存
            builder.save_checkpoint(
                base_model, optimizer, epoch,
                Loss_Metric(losses.avg(0)),
                Loss_Metric(losses.avg(0)),
                'ckpt-best',
                args, logger=logger
            )

            # 新增标准格式保存
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': base_model.state_dict(),
                'train_loss': losses.avg(0),
                'task_losses': task_loss_dict,
                'config': config.__dict__,
                'args': args.__dict__
            }
            torch.save(
                best_checkpoint,
                os.path.join(args.experiment_path, 'checkpoints', 'best_model.pth')
            )
            logger.info(f'New best model saved at epoch {epoch} with train loss {losses.avg(0):.4f}')

        torch.cuda.empty_cache()  # 在每个epoch结束后添加
    # ==== 训练结束处理 ====
    # 保存最终模型（原始格式）
    builder.save_checkpoint(
        base_model, optimizer, epoch,
        Loss_Metric(losses.avg(0)),
        Loss_Metric(best_train_loss),
        'ckpt-last',
        args, logger=logger
    )

    # 绘制损失曲线
    loss_tracker.plot_loss(args.experiment_path)

    # 关闭日志写入器
    if train_writer is not None:
        train_writer.close()
    if val_writer is not None:
        val_writer.close()