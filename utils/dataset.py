# utils/dataset.py
import torch
from torch.utils.data import Dataset
import numpy as np
import itertools
from collections import Counter
import pandas as pd
import logging


# --- 特征提取函数 (Kmer 和 CKSNAP 不再被主函数使用，但保留) ---
def CKSNAP(sequence, gap=3):
    """
    计算 CKSNAP (Composition of K-Spaced Amino Acid Pairs) 特征。
    这里适配于DNA/RNA序列。
    """
    AA = 'ACGT'  # 核苷酸类型
    code = []
    aaPairs = []
    for aa1 in AA:
        for aa2 in AA:
            aaPairs.append(aa1 + aa2)  # 生成所有可能的两核苷酸对

    for g in range(gap + 1):  # 遍历所有间距
        myDict = {pair: 0.0 for pair in aaPairs}
        current_sum = 0
        for index1 in range(len(sequence)):
            index2 = index1 + g + 1
            if index1 < len(sequence) and index2 < len(sequence) and \
                    sequence[index1] in AA and sequence[index2] in AA:
                myDict[sequence[index1] + sequence[index2]] += 1
                current_sum += 1
        for pair in aaPairs:
            if current_sum == 0:
                code.append(0.0)
            else:
                code.append(myDict[pair] / current_sum)
    return np.array(code, dtype=np.float32)


def Kmer(sequence, k=3):
    """
    计算 k-mer 频率特征。
    """
    kmers = [sequence[i:i + k] for i in range(len(sequence) - k + 1)]
    # 生成所有可能的 k-mer 组合作为表头
    header_kmers = [''.join(p) for p in itertools.product('ACGT', repeat=k)]
    kmer_len = len(header_kmers)
    if not kmers:
        return np.zeros(kmer_len, dtype=np.float32)

    count = Counter(kmers)  # 统计 k-mer 出现次数
    total_kmers = len(kmers)
    code = np.zeros(kmer_len, dtype=np.float32)
    for i, k_val in enumerate(header_kmers):
        code[i] = count.get(k_val, 0) / total_kmers  # 计算频率
    return code


def binary_encode(sequence_str):
    """
    将DNA/RNA序列进行One-Hot编码。
    A:[1,0,0,0], C:[0,1,0,0], G:[0,0,1,0], T/U:[0,0,0,1], N:[0,0,0,0]
    """
    Encode = {'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0], 'G': [0, 0, 1, 0], 'T': [0, 0, 0, 1], 'U': [0, 0, 0, 1],
              'N': [0, 0, 0, 0]}
    # 过滤掉非法字符，替换为 'N'
    valid_seq = "".join([s if s in Encode else 'N' for s in sequence_str.upper()])
    return np.array([Encode.get(x, [0, 0, 0, 0]) for x in valid_seq], dtype=np.float32)


def calculate_chem_properties(sequence_str):
    """
    计算序列的化学属性特征 (3种基本化学属性 + 1种累积频率)。
    """
    bases = {'A': [1, 1, 1], 'C': [0, 1, 0], 'G': [1, 0, 0], 'T': [0, 0, 1], 'U': [0, 0, 1], 'N': [0, 0, 0]}
    valid_seq = "".join([s if s in bases else 'N' for s in sequence_str.upper()])
    features = []
    cba, cbc, cbt, cbg, cbn = 0, 0, 0, 0, 0  # A, C, T/U, G, N 的计数
    for i, nucleotide in enumerate(valid_seq):
        prop = bases.get(nucleotide, [0, 0, 0])[:]
        current_count_for_type = 0
        if nucleotide == 'A':
            cba += 1
            current_count_for_type = cba
        elif nucleotide == 'C':
            cbc += 1
            current_count_for_type = cbc
        elif nucleotide == 'G':
            cbg += 1
            current_count_for_type = cbg
        elif nucleotide == 'T' or nucleotide == 'U':
            cbt += 1
            current_count_for_type = cbt
        else:  # 'N' 或其他未知字符
            cbn += 1
            current_count_for_type = cbn
        # 添加累积频率特征
        prop.append(np.round(current_count_for_type / float(i + 1), 3) if (i + 1) > 0 else 0.0)
        features.append(prop)
    return np.array(features, dtype=np.float32)


def ENAC(sequence_str, window=5):
    """
    计算 ENAC (Enhanced Nucleic Acid Composition) 特征。
    为每个核苷酸计算其在滑动窗口中的频率。
    """
    AA = 'ACGT'
    valid_seq = "".join([s if s in AA else 'N' for s in sequence_str.upper()])
    # 对序列进行 N 填充，以便在边缘也能计算完整窗口
    sequence_padded = "N" * (window // 2) + valid_seq + "N" * (window // 2)
    code = []
    if len(valid_seq) == 0:  # 处理空序列的情况
        return np.zeros((0, 4), dtype=np.float32)
    for j in range(len(valid_seq)):
        sub_sequence = sequence_padded[j: j + window]
        count = Counter(sub_sequence)
        sub_code = [count.get(aa_char, 0) / window for aa_char in AA]
        code.append(sub_code)
    result = np.array(code, dtype=np.float32)
    if result.shape[0] != len(valid_seq):
        logging.warning(
            f"ENAC 输出长度不匹配: 预期 {len(valid_seq)}, 得到 {result.shape[0]}。序列: {sequence_str[:10]}...")
        # 如果结果为空但有效序列不为空，则返回正确形状的零数组
        if result.shape[0] == 0 and len(valid_seq) > 0:
            return np.zeros((len(valid_seq), 4), dtype=np.float32)
    return result


def EIIP(sequence_str):
    """
    计算 EIIP (Electron-Ion Interaction Pseudopotentials) 特征。
    """
    dic = {'A': [0.1260], 'C': [0.1340], 'G': [0.0806], 'T': [0.1335], 'U': [0.1335], 'N': [0.0]}
    valid_seq = "".join([s if s in dic else 'N' for s in sequence_str.upper()])
    return np.array([dic.get(x, [0.0]) for x in valid_seq], dtype=np.float32)


# <<<--- 移除: get_secondary_structure_features 函数及其内容 ---
# def get_secondary_structure_features(sequence_str, fixed_length=41):
#     """
#     计算RNA二级结构特征。
#     """
#     # ... (此函数将从代码中移除) ...
#     pass


# <<<--- 已修改: 更新主特征提取函数 (移除结构特征) --->>>
def get_all_handcrafted_features(sequence_str_raw, fixed_length=41):
    """
    提取所有特征并确保它们具有正确的形状和固定长度。
    现在不再使用二级结构特征。
    """
    # 将 U 替换为 T，并过滤非法字符
    sequence_str = sequence_str_raw.upper().replace('U', 'T')
    sequence_str = "".join([s if s in 'ACGTN' else 'N' for s in sequence_str])

    # 根据 fixed_length 截断或填充序列
    if len(sequence_str) > fixed_length:
        sequence_std = sequence_str[:fixed_length]
    elif len(sequence_str) < fixed_length:
        sequence_std = sequence_str + 'N' * (fixed_length - len(sequence_str))
    else:
        sequence_std = sequence_str

    # --- 计算序列级特征 (L, C) ---
    one_hot_feat = binary_encode(sequence_std)
    chem_feat = calculate_chem_properties(sequence_std)
    eiip_feat = EIIP(sequence_std)
    enac_feat = ENAC(sequence_std, window=5)

    # --- 移除: 调用二级结构特征函数 ---
    # structure_feat = get_secondary_structure_features(sequence_std, fixed_length)  # 形状: (6,)

    # --- 验证并填充/截断序列级特征以达到固定长度 L ---
    features_to_pad = {
        "one_hot": (one_hot_feat, 4),
        "chem": (chem_feat, 4),
        "eiip": (eiip_feat, 1),
        "enac": (enac_feat, 4),
    }
    padded_features = {}
    for name, (feat, channels) in features_to_pad.items():
        if feat.shape[0] == fixed_length:
            padded_features[name] = feat
        elif feat.shape[0] > fixed_length:
            logging.warning(f"特征 '{name}' 长度 {feat.shape[0]} > 固定长度 {fixed_length}。正在截断。")
            padded_features[name] = feat[:fixed_length, :]
        else:
            padding_rows = fixed_length - feat.shape[0]
            padding = np.zeros((padding_rows, channels), dtype=np.float32)
            padded_features[name] = np.vstack((feat, padding))
        # 再次检查最终形状是否正确
        if padded_features[name].shape != (fixed_length, channels):
            raise ValueError(
                f"特征 '{name}' 的最终形状不匹配。期望 {(fixed_length, channels)}, 得到 {padded_features[name].shape}")

    # 返回所有处理好的特征 (现在是一个包含4个元素的元组)
    return (
        padded_features["one_hot"],
        padded_features["chem"],
        padded_features["eiip"],
        padded_features["enac"]
        # 移除 structure_feat
    )


# --- 更新后的 Dataset 类 (已修改：期望4个特征) ---
class CustomFeatureDataset(Dataset):
    def __init__(self, processed_data_path):
        """
        初始化数据集，直接从预处理好的 .pt 文件加载。
        """
        try:
            logging.info(f"正在从以下位置加载预处理数据: {processed_data_path}")
            self.data = torch.load(processed_data_path)
            if not isinstance(self.data, list):
                raise TypeError("加载的数据不是预期的列表格式。")
            if len(self.data) == 0:
                logging.warning(f"加载的数据列表为空: {processed_data_path}")
            else:
                # <<<--- 已修改: 验证第一个数据项的结构，特征元组的长度现在是4 --->>>
                first_item = self.data[0]
                if not (isinstance(first_item, tuple) and len(first_item) == 2 and
                        isinstance(first_item[0], tuple) and len(first_item[0]) == 4 and  # 从 5 变为 4
                        isinstance(first_item[1], torch.Tensor)):
                    raise TypeError(f"数据项结构与预期 ((4_features...), label) 不符: {first_item}")  # 文本也已修改

            logging.info(f"成功加载 {len(self.data)} 个预处理数据项。")

        except FileNotFoundError:
            logging.error(f"错误: 预处理数据文件未找到: {processed_data_path}")
            raise
        except Exception as e:
            logging.error(f"加载或解析预处理数据文件 {processed_data_path} 时出错: {e}")
            raise

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 返回预处理好的元组: ((f1, f2, f3, f4), label)
        return self.data[idx]

