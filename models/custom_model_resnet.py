# models/custom_model_resnet.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# --- 残差块：已修改为使用 GroupNorm 和 GELU 激活函数 ---
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)

        # --- 修改: BatchNorm1d 替换为 GroupNorm ---
        # 确保 num_groups 至少为 1，并尝试使其为 out_channels 的因子
        num_groups = max(1, out_channels // 8)
        self.bn1 = nn.GroupNorm(num_groups, out_channels)

        # --- 修改: ReLU 替换为 GELU ---
        self.activation = nn.GELU()

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)

        # --- 修改: BatchNorm1d 替换为 GroupNorm ---
        self.bn2 = nn.GroupNorm(num_groups, out_channels)  # 使用相同的 num_groups

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            # --- 修改: 快捷连接中的 BatchNorm1d 替换为 GroupNorm ---
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups, out_channels)  # 使用相同的 num_groups
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.activation(out)  # 使用 GELU
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.activation(out)  # 使用 GELU
        return out


# --- ECABlock (ECA-Net) ---
class ECABlock(nn.Module):
    """
    高效通道注意力 (ECA) 块，用于1D CNN。
    通过1D卷积实现通道维度的注意力。
    """

    def __init__(self, channel, gamma=2, b=1):
        super(ECABlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)  # 全局平均池化

        # 计算自适应的卷积核大小 k
        t = int(abs((math.log(channel, 2) + b) / gamma))
        # 确保 k 为奇数
        k = t if t % 2 else t + 1

        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _ = x.size()  # x 的形状: (batch_size, channels, sequence_length)

        # 压缩操作: (batch_size, channels, 1)
        y = self.avg_pool(x)

        # 转置维度为 (batch_size, 1, channels) 以进行1D卷积，然后在通道维度上应用1D卷积
        y = self.conv(y.transpose(-1, -2)).transpose(-1, -2)

        # 激励操作: (batch_size, channels, 1)
        y = self.sigmoid(y)

        return x * y.expand_as(x)  # 用通道权重缩放特征图


# <<<--- 已修改: CustomModel 结构，ECABlock 放置在各分支融合之前 --->>>
class CustomModel(nn.Module):
    def __init__(self, sequence_length=41):
        super(CustomModel, self).__init__()

        # --- CNN 特征提取通道 (保持不变) ---
        self.res_block1_1 = ResidualBlock(in_channels=4, out_channels=64)
        self.res_block1_2 = ResidualBlock(in_channels=64, out_channels=32)
        self.max_pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.res_block2_1 = ResidualBlock(in_channels=4, out_channels=64)
        self.res_block2_2 = ResidualBlock(in_channels=64, out_channels=32)
        self.max_pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.res_block3_1 = ResidualBlock(in_channels=1, out_channels=64)
        self.res_block3_2 = ResidualBlock(in_channels=64, out_channels=16)
        self.max_pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.res_block4_1 = ResidualBlock(in_channels=4, out_channels=64)
        self.res_block4_2 = ResidualBlock(in_channels=64, out_channels=32)
        self.max_pool4 = nn.MaxPool1d(kernel_size=2, stride=2)

        # <<<--- 新增: 在各分支池化后，融合前应用 ECABlock ---
        # 根据各分支输出通道数初始化 ECABlock
        self.eca_block1 = ECABlock(channel=32)  # for x1 (one_hot)
        self.eca_block2 = ECABlock(channel=32)  # for x2 (chem)
        self.eca_block3 = ECABlock(channel=16)  # for x3 (eiip)
        self.eca_block4 = ECABlock(channel=32)  # for x4 (enac)

        # --- 合并后的残差块和池化 (通道数不变，因为 ECABlock 只调整权重，不改变通道数) ---
        self.dropout1 = nn.Dropout(0.3)
        # 合并通道数: 32 (from x1) + 32 (from x2) + 16 (from x3) + 32 (from x4) = 112
        self.res_block_merged_1 = ResidualBlock(in_channels=112, out_channels=32)
        self.max_pool_merged_1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.3)

        # 后续的两个残差块
        self.res_block_merged_2 = ResidualBlock(in_channels=32, out_channels=16)
        self.res_block_merged_3 = ResidualBlock(in_channels=16, out_channels=16)

        self.flatten = nn.Flatten()

        # CNN 路径的最终全连接层
        # 序列长度经过 MaxPool1d(kernel_size=2, stride=2) 两次后变为原来的 1/4
        # (sequence_length / 2) / 2 = sequence_length / 4
        # fc1_input_features 仍是 16 * (sequence_length // 4)，因为 res_block_merged_3 的输出通道是 16
        fc1_input_features = 16 * (sequence_length // 4)
        self.fc1 = nn.Linear(fc1_input_features, 64)
        self.bn_fc1 = nn.BatchNorm1d(64)
        self.dropout3 = nn.Dropout(0.85)

        # --- 移除: RNA 二级结构特征的处理路径 ---
        # self.fc_struct_1 = nn.Linear(6, 16)
        # self.bn_struct_1 = nn.BatchNorm1d(16)
        # self.dropout_struct = nn.Dropout(0.3)
        # self.fc_struct_2 = nn.Linear(16, 8)
        # self.bn_struct_2 = nn.BatchNorm1d(8)

        # --- 最终的分类层 (输入维度已调整) ---
        # 现在只连接 CNN 路径的特征 (64维)
        self.fc_final_1 = nn.Linear(64, 32)
        self.bn_final_1 = nn.BatchNorm1d(32)
        self.fc_final_2 = nn.Linear(32, 2)

    # <<<--- forward 方法只接受 4 个特征输入，并按照新的逻辑处理 ---
    def forward(self, x1_one_hot, x2_chem, x3_eiip, x4_enac):
        # 置换输入维度 (保持不变)
        x1 = x1_one_hot.permute(0, 2, 1)
        x2 = x2_chem.permute(0, 2, 1)
        x3 = x3_eiip.permute(0, 2, 1)
        x4 = x4_enac.permute(0, 2, 1)

        # --- 各自的残差块和池化 ---
        x1 = self.res_block1_1(x1)
        x1 = self.res_block1_2(x1)
        x1 = self.max_pool1(x1)  # out_channels=32

        x2 = self.res_block2_1(x2)
        x2 = self.res_block2_2(x2)
        x2 = self.max_pool2(x2)  # out_channels=32

        x3 = self.res_block3_1(x3)
        x3 = self.res_block3_2(x3)
        x3 = self.max_pool3(x3)  # out_channels=16

        x4 = self.res_block4_1(x4)
        x4 = self.res_block4_2(x4)
        x4 = self.max_pool4(x4)  # out_channels=32

        # <<<--- 在融合前应用 ECABlock ---
        x1_att = self.eca_block1(x1)
        x2_att = self.eca_block2(x2)
        x3_att = self.eca_block3(x3)
        x4_att = self.eca_block4(x4)

        # --- 合并 CNN 特征 (总通道数 32+32+16+32 = 112) ---
        x_cnn_merged = torch.cat((x1_att, x2_att, x3_att, x4_att), dim=1)
        x_cnn_merged = self.dropout1(x_cnn_merged)

        # --- 融合后的三个残差块和池化 ---
        x_cnn_merged = self.res_block_merged_1(x_cnn_merged)  # 112 -> 32 channels
        x_cnn_merged = self.max_pool_merged_1(x_cnn_merged)
        x_cnn_merged = self.dropout2(x_cnn_merged)  # 32 channels

        x_cnn_merged_next = self.res_block_merged_2(x_cnn_merged)  # 32 -> 16 channels
        x_cnn_merged_final = self.res_block_merged_3(x_cnn_merged_next)  # 16 -> 16 channels

        # --- 展平并连接全连接层 ---
        x_flattened = self.flatten(x_cnn_merged_final)  # 输入 16 channels

        x_cnn_fc = F.relu(self.bn_fc1(self.fc1(x_flattened)))
        x_cnn_fc = self.dropout3(x_cnn_fc)  # 形状: [B, 64]

        # --- 移除: 结构特征路径处理 --- (这部分保持移除状态)

        # --- 最终拼接和分类 (只使用 CNN 路径的特征) ---
        x_final_cat = x_cnn_fc

        x_final = F.relu(self.bn_final_1(self.fc_final_1(x_final_cat)))
        x_final = self.fc_final_2(x_final)

        return x_final

