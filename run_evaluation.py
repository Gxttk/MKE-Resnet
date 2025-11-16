# run_evaluation.py
# (新脚本 - 替代 test.py 和 evaluation.py)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import logging
import os
import yaml
import sys
from sklearn.metrics import (matthews_corrcoef, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)

# 导入项目模块
try:
    #
    from utils.dataset import CustomFeatureDataset
    #
    from models.custom_model_resnet import CustomModel
except ImportError:
    logging.critical("无法导入 'utils.dataset' 或 'models.custom_model_resnet'。")
    logging.critical("请确保您在项目的根目录中运行此脚本。")
    sys.exit(1)

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def evaluate_final_model(model_path, data_path, config):
    """
    加载单个模型和单个数据集, 并打印评估指标。
    (此逻辑基于原 evaluation.py)
    """

    # 1. 检查文件
    if not os.path.exists(model_path):
        logging.error(f"模型文件未找到: {model_path}")
        logging.error("请确保您已将训练好的模型复制到 config.yaml 中 'best_model_path' 指定的位置。")
        return
    if not os.path.exists(data_path):
        logging.error(f"处理后的数据文件未找到: {data_path}")
        logging.error("请先运行 'python data_process.py'。")
        return

    # 2. 获取配置和设备
    try:
        TEST_BATCH_SIZE = config.get('batch_size', 64)
        DEVICE_NAME = config.get('device', 'cpu')
        FIXED_SEQUENCE_LENGTH = config.get('fixed_sequence_length', 41)
        NUM_WORKERS = config.get('num_workers', 0)

        if DEVICE_NAME == 'cuda' and not torch.cuda.is_available():
            DEVICE_NAME = 'cpu'
        DEVICE = torch.device(DEVICE_NAME)
        logging.info(f"使用设备: {DEVICE}")

    except Exception as e:
        logging.error(f"解析配置时出错: {e}")
        return

    # 3. 加载数据
    try:
        #
        test_dataset = CustomFeatureDataset(data_path)
        if len(test_dataset) == 0:
            logging.error(f"错误: 测试数据集为空: {data_path}。")
            return
        test_loader = DataLoader(
            test_dataset,
            batch_size=TEST_BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS
        )
    except Exception as e:
        logging.error(f"加载测试数据时出错: {e}。")
        return

    # 4. 加载模型
    try:
        #
        model = CustomModel(sequence_length=FIXED_SEQUENCE_LENGTH)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()  # 设为评估模式
    except Exception as e:
        logging.error(f"加载模型时出错: {e}")
        return

    # 5. 评估 (基于 _evaluate_model_metrics)
    logging.info("正在运行评估...")
    all_labels_list = []
    all_preds_list = []
    all_probs_list = []

    with torch.no_grad():
        for features_tuple, labels in test_loader:
            try:
                # (模型现在需要4个特征输入)
                f_list = [f.to(DEVICE) for f in features_tuple]
                labels = labels.to(DEVICE)

                outputs = model(*f_list)  #
                probabilities = F.softmax(outputs, dim=1)
                predicted_classes = torch.argmax(probabilities, dim=1)

                all_labels_list.append(labels.cpu().numpy())
                all_preds_list.append(predicted_classes.cpu().numpy())
                all_probs_list.append(probabilities[:, 1].cpu().numpy())
            except Exception as e:
                logging.error(f"模型评估批次时出错: {e}")
                continue

    all_labels = np.concatenate(all_labels_list)
    all_preds = np.concatenate(all_preds_list)
    all_probs = np.concatenate(all_probs_list)

    # 6. 计算和打印指标
    metrics = {}
    try:
        metrics['accuracy'] = accuracy_score(all_labels, all_preds)
        metrics['precision'] = precision_score(all_labels, all_preds, zero_division=0)
        metrics['recall'] = recall_score(all_labels, all_preds, zero_division=0)
        metrics['f1'] = f1_score(all_labels, all_preds, zero_division=0)
        metrics['mcc'] = matthews_corrcoef(all_labels, all_preds)
        if len(np.unique(all_labels)) > 1:
            metrics['auc'] = roc_auc_score(all_labels, all_probs)
        else:
            metrics['auc'] = 0.5
    except Exception as e:
        logging.error(f"计算评估指标时出错: {e}")

    # 7. 打印最终结果
    print(f"\n--- [最终评估结果] ---")
    print(f"  模型: {os.path.basename(model_path)}")
    print(f"  数据: {os.path.basename(data_path)}")
    print(f"  ------------------------------------------")
    print(f"  Accuracy (ACC):  {metrics.get('accuracy', 0.0):.4f}")
    print(f"  Precision (PRE): {metrics.get('precision', 0.0):.4f}")
    print(f"  Recall (REC):    {metrics.get('recall', 0.0):.4f}")
    print(f"  F1-Score (F1):   {metrics.get('f1', 0.0):.4f}")
    print(f"  Matthews (MCC):  {metrics.get('mcc', 0.0):.4f}")
    print(f"  AUC:             {metrics.get('auc', 0.0):.4f}")
    print("---------------------------------------------")


def main():
    logging.info("--- 启动 [模型评估] 脚本 ---")
    config_path = "config/config.yaml"

    try:
        with open(config_path, "r", encoding='utf-8') as f:
            GLOBAL_CONFIG = yaml.safe_load(f)
    except Exception as e:
        logging.critical(f"无法加载配置文件: {e}")
        return

    jobs = GLOBAL_CONFIG.get('evaluation_jobs', [])
    if not jobs:
        logging.warning("配置文件中未定义 'evaluation_jobs'。")
        return

    for job in jobs:
        job_name = job.get('name', 'UnknownJob')
        logging.info(f"\n===== 正在运行评估作业: {job_name} =====")

        model_path = job.get('best_model_path')
        data_path = job.get('processed_data_path')

        if not model_path or not data_path:
            logging.error(f"作业 '{job_name}' 配置不完整 (缺少 'best_model_path' 或 'processed_data_path')。跳过。")
            continue

        # (核心) 调用评估函数
        evaluate_final_model(model_path, data_path, GLOBAL_CONFIG)


if __name__ == "__main__":
    main()