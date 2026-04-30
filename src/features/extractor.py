import numpy as np
from data.preprocessor import preprocess_ecg, detect_r_peaks
from scipy.signal import find_peaks
import pywt

def detect_p_wave(filtered_signal, r_peak_idx, fs=360):
    """
    检测P波位置并提取P波特征
    
    参数:
        filtered_signal: 预处理后的ECG信号
        r_peak_idx: R峰位置索引
        fs: 采样率
    
    返回:
        p_wave_features: P波特征 [p_amplitude, p_width, p_area, pr_interval]
    """
    # 在R峰前0.1~0.2秒范围内搜索P波
    search_start = max(0, r_peak_idx - int(0.25 * fs))  # R峰前0.25秒
    search_end = max(0, r_peak_idx - int(0.08 * fs))    # R峰前0.08秒
    
    if search_start >= search_end:
        return [0, 0, 0, 0]  # 无法检测P波
    
    # 在搜索范围内找峰值（P波）
    search_window = filtered_signal[search_start:search_end]
    
    # 使用平滑后的信号检测P波
    from scipy.ndimage import gaussian_filter1d
    smoothed_window = gaussian_filter1d(search_window, sigma=2)
    
    # 找局部最大值
    peaks, properties = find_peaks(smoothed_window, height=np.std(smoothed_window)*0.3, distance=int(0.02*fs))
    
    if len(peaks) == 0:
        return [0, 0, 0, 0]  # 未检测到P波
    
    # 选择最显著的P波（幅度最大的）
    p_peak_idx = peaks[np.argmax(smoothed_window[peaks])]
    p_peak_global_idx = search_start + p_peak_idx
    
    # 计算P波特征
    p_amplitude = smoothed_window[p_peak_idx]  # P波幅度
    
    # 计算P波宽度（使用半峰宽）
    half_height = p_amplitude / 2
    # 找P波起始和结束点
    left_idx = p_peak_idx
    right_idx = p_peak_idx
    while left_idx > 0 and smoothed_window[left_idx] > half_height:
        left_idx -= 1
    while right_idx < len(smoothed_window) - 1 and smoothed_window[right_idx] > half_height:
        right_idx += 1
    p_width = (right_idx - left_idx) / fs  # P波宽度（秒）
    
    # 计算P波面积
    p_area = np.sum(np.abs(search_window[left_idx:right_idx+1]))
    
    # 计算PR间期
    pr_interval = (r_peak_idx - p_peak_global_idx) / fs  # PR间期（秒）
    
    return [p_amplitude, p_width, p_area, pr_interval]

def calculate_rr_variability(r_peaks, current_idx, window_size=5):
    """
    计算局部RR间期变异性
    
    参数:
        r_peaks: R峰位置数组
        current_idx: 当前R峰索引
        window_size: 窗口大小（心拍数）
    
    返回:
        variability_features: RR间期变异性特征 [std, cv, mean, min, max]
    """
    # 获取局部窗口
    start_idx = max(0, current_idx - window_size // 2)
    end_idx = min(len(r_peaks), current_idx + window_size // 2 + 1)
    
    if end_idx - start_idx < 3:
        return [0, 0, 0, 0, 0]  # 数据不足
    
    # 计算RR间期
    local_rr = []
    for i in range(start_idx, end_idx - 1):
        rr = r_peaks[i+1] - r_peaks[i]
        local_rr.append(rr)
    
    local_rr = np.array(local_rr)
    
    # 计算变异性指标
    rr_mean = np.mean(local_rr)
    rr_std = np.std(local_rr)
    rr_cv = rr_std / rr_mean if rr_mean != 0 else 0  # 变异系数
    rr_min = np.min(local_rr)
    rr_max = np.max(local_rr)
    
    return [rr_std, rr_cv, rr_mean, rr_min, rr_max]

def extract_wavelet_features(signal_segment, wavelet='db6', level=4):
    """
    使用小波变换提取特征
    
    参数:
        signal_segment: 信号片段
        wavelet: 小波基函数
        level: 分解层数
    
    返回:
        wavelet_features: 小波特征 [能量, 熵, 峰值等]
    """
    try:
        # 进行小波分解
        coeffs = pywt.wavedec(signal_segment, wavelet, level=level)
        
        features = []
        
        # 提取各层细节系数的统计特征
        for i, coeff in enumerate(coeffs):
            # 能量
            energy = np.sum(np.square(coeff))
            features.append(energy)
            
            # 标准差
            std = np.std(coeff)
            features.append(std)
            
            # 峰值
            peak = np.max(np.abs(coeff))
            features.append(peak)
            
            # 高频分量（细节系数）的能量占比（对A类检测重要）
            if i > 0:  # 细节系数
                high_freq_energy_ratio = energy / (np.sum([np.sum(np.square(c)) for c in coeffs]) + 1e-10)
                features.append(high_freq_energy_ratio)
        
        return features
    except:
        # 如果小波变换失败，返回零特征
        return [0] * (level * 4)

def extract_features(data, labels):
    """
    提取ECG特征（增强版，包含A类敏感特征）
    
    参数:
        data: ECG信号数据列表
        labels: 标注数据列表
    
    返回:
        features: 提取的特征矩阵
        feature_labels: 特征标签
    """
    all_features = []
    all_labels = []
    fs = 360  # 采样率
    
    for i, (ecg_signal, annotation) in enumerate(zip(data, labels)):
        # 预处理信号
        filtered_signal = preprocess_ecg(ecg_signal)
        
        # 提取R峰位置（使用标注的R峰位置）
        r_peaks = annotation.sample
        symbols = annotation.symbol
        
        # 提取特征
        for j in range(1, len(r_peaks) - 1):
            # ========== 基础特征 ==========
            # 计算RR间期
            rr_prev = r_peaks[j] - r_peaks[j-1]
            rr_next = r_peaks[j+1] - r_peaks[j]
            
            # 计算RR间期的变化率
            rr_ratio = rr_next / rr_prev if rr_prev != 0 else 0
            
            # 计算QRS宽度（使用信号的一阶导数来检测QRS波的起始和结束）
            qrs_window = filtered_signal[max(0, r_peaks[j]-100):min(len(filtered_signal), r_peaks[j]+100)]
            qrs_derivative = np.abs(np.diff(qrs_window))
            qrs_energy = np.sum(qrs_derivative)
            
            # 计算R波振幅
            r_window = filtered_signal[max(0, r_peaks[j]-20):min(len(filtered_signal), r_peaks[j]+20)]
            r_amplitude = np.max(r_window) - np.min(r_window)
            
            # 计算信号能量
            signal_energy = np.sum(np.square(filtered_signal[max(0, r_peaks[j]-100):min(len(filtered_signal), r_peaks[j]+100)]))
            
            # ========== A类敏感特征 ==========
            # 1. P波检测特征
            p_wave_features = detect_p_wave(filtered_signal, r_peaks[j], fs)
            
            # 2. 局部RR间期变异性
            rr_variability = calculate_rr_variability(r_peaks, j, window_size=5)
            
            # 3. 小波变换特征（提取心拍片段）
            beat_segment = filtered_signal[max(0, r_peaks[j]-150):min(len(filtered_signal), r_peaks[j]+150)]
            # 确保片段长度一致
            if len(beat_segment) < 300:
                beat_segment = np.pad(beat_segment, (0, 300 - len(beat_segment)), 'constant')
            else:
                beat_segment = beat_segment[:300]
            
            wavelet_features = extract_wavelet_features(beat_segment, wavelet='db6', level=4)
            
            # ========== 构建特征向量 ==========
            features = [
                # 基础特征
                rr_prev, rr_next, rr_ratio, 
                qrs_energy, r_amplitude, signal_energy,
                
                # P波特征 [p_amplitude, p_width, p_area, pr_interval]
                *p_wave_features,
                
                # RR间期变异性 [std, cv, mean, min, max]
                *rr_variability,
                
                # 小波特征
                *wavelet_features
            ]
            
            # 标记标签（统一为3类）
            symbol = symbols[j]
            if symbol in ['N', 'L', 'R', 'e', 'j']:
                all_features.append(features)
                all_labels.append('N')  # N类：正常及束支阻滞心搏
            elif symbol in ['V', 'E']:
                all_features.append(features)
                all_labels.append('V')  # V类：室性早搏
            elif symbol in ['A', 'a', 'J', 'S']:
                all_features.append(features)
                all_labels.append('A')  # A类：房性早搏
            # 其他标注（如 F, f, Q 等）直接丢弃，不参与训练与评估
    
    return np.array(all_features), np.array(all_labels)
