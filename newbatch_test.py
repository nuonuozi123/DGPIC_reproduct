import subprocess
import re
import pandas as pd
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import torch
import gc


def run_single_test(epoch_num):
    """
    运行单个epoch的测试命令并提取结果，增强内存清理
    """
    # 构建命令 - 使用绝对路径避免问题
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, f"experiments/exp/DGPIC_scanobjectnn/checkpoints/model_epoch_{epoch_num}.pth")

    cmd = [
        "python", "test_dg.py",
        "--config", "cfgs/DGPIC_scanobjectnn.yaml",
        "--exp_name", "DGPIC_scanobjectnn",
        "--ckpts", ckpt_path
    ]

    try:
        # 运行前先清理内存
        torch.cuda.empty_cache()
        gc.collect()

        # 运行命令并捕获输出
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

        # 处理命令执行结果
        if result.returncode == 0:
            output = result.stdout
            # 解析输出提取loss值
            recon_loss = re.search(r"Test in reconstruction, loss = (\d+\.\d+)", output)
            denoise_loss = re.search(r"Test in denoising, loss = (\d+\.\d+)", output)
            registration_loss = re.search(r"Test in registration, loss = (\d+\.\d+)", output)

            recon_val = float(recon_loss.group(1)) if recon_loss else None
            denoise_val = float(denoise_loss.group(1)) if denoise_loss else None
            registration_val = float(registration_loss.group(1)) if registration_loss else None

            return {
                "epoch": epoch_num,
                "reconstruction_loss": recon_val,
                "denoising_loss": denoise_val,
                "registration_loss": registration_val,
                "status": "success"
            }
        else:
            # 返回详细的错误信息
            return {
                "epoch": epoch_num,
                "reconstruction_loss": None,
                "denoising_loss": None,
                "registration_loss": None,
                "status": f"command_failed (returncode: {result.returncode})",
                "raw_stderr": result.stderr,  # 捕获错误输出
                "raw_stdout": result.stdout  # 捕获标准输出
            }

    except subprocess.TimeoutExpired as e:
        # 处理超时异常
        return {
            "epoch": epoch_num,
            "reconstruction_loss": None,
            "denoising_loss": None,
            "registration_loss": None,
            "status": "timeout",
            "raw_stderr": e.stderr if e.stderr else "",
            "raw_stdout": e.stdout if e.stdout else ""
        }
    except Exception as e:
        # 处理其他异常
        import traceback
        return {
            "epoch": epoch_num,
            "reconstruction_loss": None,
            "denoising_loss": None,
            "registration_loss": None,
            "status": f"exception: {str(e)}",
            "traceback": traceback.format_exc()
        }
    finally:
        # 确保最终清理
        if 'result' in locals():
            del result  # 删除result对象
        torch.cuda.empty_cache()
        gc.collect()


def run_all_tests(start_epoch, end_epoch, max_workers=1):
    """批量运行从start_epoch到end_epoch-1的测试"""
    results = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 打印要测试的epoch范围
        print(f"开始测试epoch {start_epoch} 到 {end_epoch - 1}")

        future_to_epoch = {executor.submit(run_single_test, epoch): epoch
                           for epoch in range(start_epoch, end_epoch)}

        for future in as_completed(future_to_epoch):
            epoch = future_to_epoch[future]
            try:
                result = future.result()
                results.append(result)
                if result['status'] != 'success':
                    # 打印详细的错误信息
                    print(f"Epoch {epoch} 测试失败: {result['status']}")
                    if 'raw_stderr' in result and result['raw_stderr']:
                        print(f"错误输出:\n{result['raw_stderr']}")
                    if 'raw_stdout' in result and result['raw_stdout']:
                        print(f"标准输出:\n{result['raw_stdout']}")
                    if 'traceback' in result:
                        print(f"堆栈跟踪:\n{result['traceback']}")
                else:
                    print(f"Epoch {epoch} 测试成功!")
            except Exception as e:
                print(f"处理Epoch {epoch}结果时发生异常: {str(e)}")
    return results

def save_to_excel(results, filename="test_results.xlsx"):
    """
    将结果保存到Excel文件
    """
    # 创建DataFrame
    df = pd.DataFrame(results)

    # 保存到Excel
    df.to_excel(filename, index=False)

    # 创建可视化图表
    create_visualization(df, filename.replace(".xlsx", "_charts.png"))

    return df


def create_visualization(df, filename="training_progress.png"):
    """
    创建训练进度可视化图表
    """
    plt.figure(figsize=(12, 8))

    # 只可视化成功的epoch
    success_df = df[df['status'] == 'success']

    # 绘制三个loss的变化曲线
    plt.subplot(2, 1, 1)
    plt.plot(success_df['epoch'], success_df['reconstruction_loss'], label='Reconstruction Loss')
    plt.plot(success_df['epoch'], success_df['denoising_loss'], label='Denoising Loss')
    plt.plot(success_df['epoch'], success_df['registration_loss'], label='Registration Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Progress: Loss Values')
    plt.legend()
    plt.grid(True)

    # 绘制最小loss标记
    plt.subplot(2, 1, 2)
    for col in ['reconstruction_loss', 'denoising_loss', 'registration_loss']:
        min_loss = success_df[col].min()
        min_epoch = success_df.loc[success_df[col].idxmin(), 'epoch']
        plt.plot(min_epoch, min_loss, 'o', markersize=8, label=f'Min {col}: {min_loss:.4f}')

    plt.xlabel('Epoch')
    plt.ylabel('Min Loss')
    plt.title('Minimum Loss Values')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def main():
    # os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    # 设置总epoch数量
    max_epochs = 300
    max_workers = 1  # 单进程
    batch_size = 300  # 减小批次大小，避免内存累积
    all_results = []

    print(f"开始运行{max_epochs + 1}个测试...")

    for start_epoch in range(0, max_epochs + 1, batch_size):
        end_epoch = min(start_epoch + batch_size, max_epochs + 1)
        print(f"正在测试epoch {start_epoch} 到 {end_epoch - 1}...")

        # 运行一批测试
        results = run_all_tests(start_epoch, end_epoch, max_workers=1)  # 确保单进程

        # 每批测试后保存临时结果，防止数据丢失
        temp_df = pd.DataFrame(results)
        temp_df.to_excel(f"temp_results_epoch_{start_epoch}_{end_epoch - 1}.xlsx", index=False)
        all_results.extend(results)

        # 强制内存清理
        torch.cuda.empty_cache()
        gc.collect()

        # 打印当前GPU内存状态（监控用）
        if torch.cuda.is_available():
            print(f"GPU内存使用情况: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB 已分配, "
                  f"{torch.cuda.memory_reserved() / 1024 ** 3:.2f} GB 保留")

    # 合并所有结果并保存
    df = pd.DataFrame(all_results)
    df.to_excel("all_test_results.xlsx", index=False)

    # 打印摘要统计（您的原有逻辑）
    success_count = sum(1 for r in all_results if r['status'] == 'success')
    print(f"\n测试完成! 成功: {success_count}, 失败: {len(all_results) - success_count}")

    if success_count > 0:
        success_df = df[df['status'] == 'success']
        best_recon = success_df.loc[success_df['reconstruction_loss'].idxmin()]
        best_denoise = success_df.loc[success_df['denoising_loss'].idxmin()]
        best_reg = success_df.loc[success_df['registration_loss'].idxmin()]

        print("\n最佳模型:")
        print(f"  重建任务 - Epoch {best_recon['epoch']}: Loss = {best_recon['reconstruction_loss']:.4f}")
        print(f"  去噪任务 - Epoch {best_denoise['epoch']}: Loss = {best_denoise['denoising_loss']:.4f}")
        print(f"  配准任务 - Epoch {best_reg['epoch']}: Loss = {best_reg['registration_loss']:.4f}")


if __name__ == "__main__":
    main()