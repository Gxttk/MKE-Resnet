# data_process.py
import torch
import pandas as pd
import numpy as np
import yaml
import os
from tqdm import tqdm
import logging
import time
from utils.dataset import get_all_handcrafted_features

# --- 配置日志 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def preprocess_and_save(positive_path, negative_path, output_path, fixed_length, is_test_set=True):
    """
    (此函数内容保持不变 - 它从 data_process.py 复制而来)
    加载原始正/负样本，提取特征，合并，并保存为 .pt 文件。
    """
    logging.info(f"正在处理数据: positive='{positive_path}', negative='{negative_path}'")
    logging.info(f"固定序列长度: {fixed_length}")

    try:
        pos_df = pd.read_csv(positive_path, header=None, names=['sequence'], encoding='utf-8')
        pos_df['label'] = 1
        neg_df = pd.read_csv(negative_path, header=None, names=['sequence'], encoding='utf-8')
        neg_df['label'] = 0
    except FileNotFoundError as e:
        logging.error(f"错误: 文件未找到: {e.filename}")
        return False

    combined_df = pd.concat([pos_df, neg_df], ignore_index=True)
    if not is_test_set:
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

    processed_data = []
    logging.info(f"开始为 {len(combined_df)} 条序列提取特征...")

    for index, row in tqdm(combined_df.iterrows(), total=combined_df.shape[0], desc="特征提取"):
        sequence = row['sequence']
        label = row['label']
        try:
            # (此函数现在返回4个特征)
            one_hot, chem, eiip, enac = get_all_handcrafted_features(
                sequence, fixed_length
            )
            features_tuple = (
                torch.tensor(one_hot, dtype=torch.float32),
                torch.tensor(chem, dtype=torch.float32),
                torch.tensor(eiip, dtype=torch.float32),
                torch.tensor(enac, dtype=torch.float32)
            )
            label_tensor = torch.tensor(label, dtype=torch.long)
            processed_data.append((features_tuple, label_tensor))
        except Exception as e:
            logging.warning(f"处理序列时出错: {e}. 跳过。")
            continue

    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    torch.save(processed_data, output_path)
    logging.info(f"预处理数据成功保存至: {output_path}")
    return True
    # --- 模拟结束 ---


def main():
    # (新) 加载全局配置
    try:
        with open("config/config.yaml", "r", encoding='utf-8') as f:
            GLOBAL_CONFIG = yaml.safe_load(f)
    except FileNotFoundError:
        logging.error("严重错误: config/config.yaml 未找到。")
        return
    except Exception as e:
        logging.error(f"严重错误: 无法加载配置文件: {e}")
        return

    fixed_length = GLOBAL_CONFIG.get('fixed_sequence_length', 41)

    # (新) 遍历评估作业
    evaluation_jobs = GLOBAL_CONFIG.get('evaluation_jobs', [])
    if not evaluation_jobs:
        logging.warning("配置文件中未定义 'evaluation_jobs'。无需处理。")
        return

    logging.info("===== 开始数据预处理 (仅评估模式) =====")
    total_success = True

    for job in evaluation_jobs:
        job_name = job.get('name', 'UnknownJob')
        logging.info(f"\n--- 正在处理作业: {job_name} ---")

        orig_paths = job.get('original_data_paths', {})
        output_path = job.get('processed_data_path')

        pos_path = orig_paths.get('independent_positive_data')
        neg_path = orig_paths.get('independent_negative_data')

        if not all([pos_path, neg_path, output_path]):
            logging.error(f"作业 '{job_name}' 的路径配置不完整。正在跳过...")
            total_success = False
            continue

        # (新) 只处理独立测试集
        if os.path.exists(pos_path) and os.path.exists(neg_path):
            logging.info(f"找到原始文件，开始处理: {job_name}")
            success = preprocess_and_save(
                pos_path,
                neg_path,
                output_path,
                fixed_length,
                is_test_set=True  # 确保数据不被打乱
            )
            if not success:
                total_success = False
        else:
            logging.warning(f"作业 '{job_name}': 原始文件未找到 ({pos_path} 或 {neg_path} 不存在)，跳过预处理。")

    if total_success:
        logging.info("\n===== 所有数据预处理成功完成！ =====")
    else:
        logging.error("\n===== 数据预处理完成，但出现错误。=====")


if __name__ == "__main__":
    main()