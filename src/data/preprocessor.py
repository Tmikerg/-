import numpy as np
from scipy.signal import butter, lfilter, find_peaks

def butter_bandpass(lowcut, highcut, fs, order=5):
    """
    设计带通滤波器
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    """
    应用带通滤波器
    """
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def preprocess_ecg(ecg_signal, fs=360):
    """
    预处理ECG信号
    
    参数:
        ecg_signal: 原始ECG信号
        fs: 采样率
    
    返回:
        filtered_signal: 预处理后的信号
    """
    # 应用带通滤波器（0.5-40Hz）
    filtered_signal = butter_bandpass_filter(ecg_signal, 0.5, 40, fs)
    
    # 归一化信号
    filtered_signal = (filtered_signal - np.mean(filtered_signal)) / np.std(filtered_signal)
    
    return filtered_signal

def segment_heartbeats(ecg_signal, r_peaks, window_size=200):
    """
    分割心拍
    
    参数:
        ecg_signal: 预处理后的ECG信号
        r_peaks: R峰位置
        window_size: 每个心拍的窗口大小
    
    返回:
        heartbeats: 分割后的单个心拍
    """
    heartbeats = []
    
    for r_peak in r_peaks:
        start = max(0, r_peak - window_size // 2)
        end = min(len(ecg_signal), r_peak + window_size // 2)
        heartbeat = ecg_signal[start:end]
        
        # 填充或截断到固定长度
        if len(heartbeat) < window_size:
            padding = window_size - len(heartbeat)
            heartbeat = np.pad(heartbeat, (0, padding), 'constant')
        elif len(heartbeat) > window_size:
            heartbeat = heartbeat[:window_size]
        
        heartbeats.append(heartbeat)
    
    return np.array(heartbeats)

def detect_r_peaks(ecg_signal, fs=360):
    """
    检测R峰
    
    参数:
        ecg_signal: 预处理后的ECG信号
        fs: 采样率
    
    返回:
        r_peaks: R峰位置
    """
    # 使用find_peaks函数检测R峰
    # 调整参数以获得更好的检测效果
    distance = int(0.2 * fs)  # 最小峰间距为0.2秒
    height = 0.5  # 峰高度阈值
    
    r_peaks, _ = find_peaks(ecg_signal, distance=distance, height=height)
    
    return r_peaks

