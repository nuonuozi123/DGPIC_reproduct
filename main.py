# 在所有import之前添加
import matplotlib
matplotlib.use('Agg')

from tools import run_net as training
from utils import parser, misc
from utils.logger import *
from utils.config import *
import time

import torch
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter
import os


def main():
    # args
    global train_writer, val_writer
    args = parser.get_args()

    # Set random seed
    if args.seed is None:
        args.seed = 65537
        print(f"Using random seed: {args.seed}")  # 打印使用的种子便于复现

    print(f"Using random seed: {args.seed}")  # 打印使用的种子便于复现
    misc.set_random_seed(args.seed, deterministic=False)

    # # 修改后的随机种子设置
    # if args.seed is None:
    #     args.seed = int(time.time() * 1000) % (2 ** 32 - 1)  # 更精确的时间戳种子
    #     print(f"Using random seed: {args.seed}")  # 打印使用的种子便于复现
    #
    # # 修改确定性设置为False以增加随机性
    # misc.set_random_seed(args.seed, deterministic=False)

    # Create experiment directory
    os.makedirs(args.experiment_path, exist_ok=True)

    # Save seed info
    with open(os.path.join(args.experiment_path, 'seed_info.txt'), 'w') as f:
        f.write(f'Seed: {args.seed}\n')
        f.write(f'Timestamp: {time.strftime("%Y%m%d_%H%M%S", time.localtime())}\n')

    # CUDA
    args.use_gpu = torch.cuda.is_available()
    if args.use_gpu:
        torch.backends.cudnn.benchmark = True

    # logger
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(args.experiment_path, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, name=args.log_name)

    # define the tensorboard writer
    if not args.test:
        train_writer = SummaryWriter(os.path.join(args.tfboard_path, 'train'))
        val_writer = SummaryWriter(os.path.join(args.tfboard_path, 'test'))

    # config
    config = get_config(args, logger=logger)

    # log
    log_args_to_file(args, 'args', logger=logger)
    log_config_to_file(config, 'config', logger=logger)

    # set random seeds
    logger.info(f'Set random seed to {args.seed}, deterministic: True')
    # 代码会自动记录使用的随机种子到seed_info.txt
    # 要复现实验，可以手动设置args.seed为之前记录的种子值

    # 👇 新增断点续训逻辑 👇
    if args.resume or args.ckpt_path:
        # 优先使用用户指定的检查点路径
        ckpt_path = args.ckpt_path if args.ckpt_path else os.path.join(args.exp_name, "ckpt-last.pth")

        if os.path.exists(ckpt_path):
            logger.info(f"✅ 恢复检查点: {ckpt_path}")
            checkpoint = torch.load(ckpt_path, map_location=train_writer.device)
            trainer.model.load_state_dict(checkpoint['model'])
            trainer.optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch'] + 1  # 从下一轮开始
            trainer.scheduler.load_state_dict(checkpoint['scheduler'])  # 若有学习率调度器
            logger.info(f"恢复至 Epoch {start_epoch}, 优化器状态已加载")
        else:
            logger.warning(f"⚠️ 检查点不存在: {ckpt_path}")
            start_epoch = 1
    else:
        start_epoch = 1
    # 👆 新增代码结束 👆

    # run
    training(args, config, train_writer, val_writer)


if __name__ == '__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,3"
    # CUDA_VISIBLE_DEVICES = 0, 1, 2, 3

    main()
    '''
    训练完成后会自动生成loss_curve.png
    包含训练和验证loss曲线
    
    每5个epoch会自动保存检查点到experiments/exp_name/checkpoints/ckpt_X.pth
    最佳模型会保存为best_model.pth
    最终模型保存为final_model.pth
    '''