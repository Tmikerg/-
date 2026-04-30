import os
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.sans-serif']=['SimHei']     #字体

def load_ecg_data(record_id):
    """
    加载ECG数据和标注
    
    参数:
        record_id: 记录ID字符串
    
    返回:
        ecg_signal: ECG信号数据
        annotation: 标注数据
    """
    # 构建正确的数据文件路径
    # 使用绝对路径确保能够找到数据库文件
    current_dir = os.path.dirname(os.path.abspath(__file__))
    record_path = os.path.join(current_dir, '..', '..', 'data', 'database', record_id)
    
    # 读取记录和标注
    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, 'atr')
    
    # 提取信号数据（使用第一导联MLII）
    ecg_signal = record.p_signal[:, 0]
    
    return ecg_signal, annotation

