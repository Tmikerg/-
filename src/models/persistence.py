import os
import json
import joblib
from datetime import datetime

# 模型保存根目录
MODEL_SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'models', 'saved')
VERSIONS_FILE = os.path.join(MODEL_SAVE_DIR, 'versions.json')

def _ensure_dir():
    """确保保存目录存在"""
    if not os.path.exists(MODEL_SAVE_DIR):
        os.makedirs(MODEL_SAVE_DIR)

def _load_versions():
    """加载版本记录"""
    if os.path.exists(VERSIONS_FILE):
        with open(VERSIONS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"versions": []}

def _save_versions(versions_data):
    """保存版本记录"""
    with open(VERSIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump(versions_data, f, ensure_ascii=False, indent=2)

def save_model(model, model_name, f1_score, scaler=None, label_map=None, extra_info=None):
    """
    保存模型到文件
    
    参数:
        model: 训练好的模型对象
        model_name: 模型名称 (xgboost/lightgbm)
        f1_score: 测试集F1分数
        scaler: 特征标准化器
        label_map: 标签映射字典
        extra_info: 额外信息字典
    
    返回:
        version: 版本号
        file_path: 保存的文件路径
    """
    _ensure_dir()
    
    # 生成版本号
    versions_data = _load_versions()
    version_num = len(versions_data["versions"]) + 1
    version = f"v{version_num}.0"
    
    # 生成文件名
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    filename = f"{model_name}_{version}_{timestamp}.joblib"
    file_path = os.path.join(MODEL_SAVE_DIR, filename)
    
    # 保存模型数据
    model_data = {
        'model': model,
        'scaler': scaler,
        'label_map': label_map or {'N': 0, 'V': 1, 'A': 2},
        'model_name': model_name,
        'version': version,
        'f1_score': f1_score,
        'timestamp': datetime.now().isoformat(),
        'extra_info': extra_info or {}
    }
    
    joblib.dump(model_data, file_path)
    print(f"模型已保存: {file_path}")
    
    # 记录版本信息
    version_info = {
        "version": version,
        "model_name": model_name,
        "f1_score": f1_score,
        "timestamp": datetime.now().isoformat(),
        "file_path": file_path
    }
    versions_data["versions"].append(version_info)
    _save_versions(versions_data)
    
    return version, file_path

def load_model(version=None):
    """
    加载模型
    
    参数:
        version: 版本号，None表示加载最新版本
    
    返回:
        model_data: 包含模型、标准化器、标签映射等的字典
    """
    _ensure_dir()
    
    versions_data = _load_versions()
    
    if not versions_data["versions"]:
        print("没有找到已保存的模型")
        return None
    
    # 选择要加载的版本
    if version is None:
        # 加载最新版本（F1分数最高的）
        best_version = max(versions_data["versions"], key=lambda x: x["f1_score"])
        file_path = best_version["file_path"]
        version = best_version["version"]
    else:
        # 加载指定版本
        found = False
        for v in versions_data["versions"]:
            if v["version"] == version:
                file_path = v["file_path"]
                found = True
                break
        if not found:
            print(f"未找到版本 {version}")
            return None
    
    if not os.path.exists(file_path):
        print(f"模型文件不存在: {file_path}")
        return None
    
    model_data = joblib.load(file_path)
    print(f"模型已加载: {version} (F1: {model_data['f1_score']:.4f})")
    
    return model_data

def get_model_versions():
    """
    获取所有模型版本信息
    
    返回:
        versions: 版本列表
    """
    versions_data = _load_versions()
    return versions_data["versions"]

def get_latest_model_info():
    """
    获取最新模型的信息
    
    返回:
        info: 模型信息字典，如果没有则返回None
    """
    versions = get_model_versions()
    if not versions:
        return None
    return max(versions, key=lambda x: x["f1_score"])

def delete_model(version):
    """
    删除指定版本的模型
    
    参数:
        version: 版本号
    
    返回:
        success: 是否成功删除
    """
    versions_data = _load_versions()
    
    for i, v in enumerate(versions_data["versions"]):
        if v["version"] == version:
            # 删除文件
            if os.path.exists(v["file_path"]):
                os.remove(v["file_path"])
            # 从记录中移除
            versions_data["versions"].pop(i)
            _save_versions(versions_data)
            print(f"模型 {version} 已删除")
            return True
    
    print(f"未找到版本 {version}")
    return False
