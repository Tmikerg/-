import os
import sys

# 添加src目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '\src')

from data.loader import load_ecg_data
from features.extractor import extract_features
from models.trainer import train_models

# 简化的DS1训练集记录（只使用2条记录以加快测试速度）
DS1_TRAIN_RECORDS = ['101', '106']

# 简化的DS1验证集记录
DS1_VAL_RECORDS = ['208']

# 简化的DS2测试集记录
DS2_RECORDS = ['100']

def main():
    """简化版本的模型训练和评估"""
    print("正在加载DS1训练集数据...")
    
    # 加载DS1训练集
    ds1_train_data = []
    ds1_train_labels = []
    
    for record in DS1_TRAIN_RECORDS:
        try:
            ecg_signal, annotation = load_ecg_data(record)
            ds1_train_data.append(ecg_signal)
            ds1_train_labels.append(annotation)
            print(f"成功加载DS1训练记录 {record}")
        except Exception as e:
            print(f"加载DS1训练记录 {record} 失败: {e}")
    
    # 提取DS1训练集特征
    print("正在提取DS1训练集特征...")
    import numpy as np
    ds1_train_features, ds1_train_labels = extract_features(ds1_train_data, ds1_train_labels)
    print(f"DS1训练集特征提取完成，共 {len(ds1_train_features)} 个样本")
    train_counts = np.unique(ds1_train_labels, return_counts=True)
    print(f"DS1训练集类别分布: {train_counts}")
    
    # 训练模型
    print("\n正在训练模型...")
    models = train_models(ds1_train_features, ds1_train_labels)
    print("模型训练完成!")
    
    # 加载DS1验证集
    print("\n正在加载DS1验证集数据...")
    ds1_val_data = []
    ds1_val_labels = []
    
    for record in DS1_VAL_RECORDS:
        try:
            ecg_signal, annotation = load_ecg_data(record)
            ds1_val_data.append(ecg_signal)
            ds1_val_labels.append(annotation)
            print(f"成功加载DS1验证记录 {record}")
        except Exception as e:
            print(f"加载DS1验证记录 {record} 失败: {e}")
    
    # 提取DS1验证集特征
    print("正在提取DS1验证集特征...")
    ds1_val_features, ds1_val_labels = extract_features(ds1_val_data, ds1_val_labels)
    print(f"DS1验证集特征提取完成，共 {len(ds1_val_features)} 个样本")
    
    # 加载DS2测试集
    print("\n正在加载DS2测试集数据...")
    ds2_data = []
    ds2_labels = []
    
    for record in DS2_RECORDS:
        try:
            ecg_signal, annotation = load_ecg_data(record)
            ds2_data.append(ecg_signal)
            ds2_labels.append(annotation)
            print(f"成功加载DS2记录 {record}")
        except Exception as e:
            print(f"加载DS2记录 {record} 失败: {e}")
    
    # 提取DS2特征
    print("正在提取DS2特征...")
    ds2_features, ds2_feature_labels = extract_features(ds2_data, ds2_labels)
    print(f"DS2特征提取完成，共 {len(ds2_features)} 个样本")
    
    # 评估模型
    print("\n正在评估模型...")
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    
    # 将标签转换为数字
    label_map = {'N': 0, 'V': 1, 'A': 2}
    ds1_train_numeric_labels = np.array([label_map[label] for label in ds1_train_labels])
    ds1_val_numeric_labels = np.array([label_map[label] for label in ds1_val_labels])
    ds2_numeric_labels = np.array([label_map[label] for label in ds2_feature_labels])
    
    # 获取模型和标准化器
    rf_model = models['random_forest']
    svm_model = models['svm']
    xgb_model = models.get('xgboost')
    lgbm_model = models.get('lightgbm')
    scaler = models['scaler']
    
    # 标准化特征
    ds1_train_features_scaled = scaler.transform(ds1_train_features)
    ds1_val_features_scaled = scaler.transform(ds1_val_features)
    ds2_features_scaled = scaler.transform(ds2_features)
    
    # 评估随机森林模型
    print("\n=== 随机森林模型评估 ===")
    rf_test_pred = rf_model.predict(ds2_features)
    print(f"DS2测试集评估:")
    print(f"准确率: {accuracy_score(ds2_numeric_labels, rf_test_pred):.4f}")
    print(f"F1分数: {f1_score(ds2_numeric_labels, rf_test_pred, average='macro'):.4f}")
    
    # 评估SVM模型
    print("\n=== SVM模型评估 ===")
    svm_test_pred = svm_model.predict(ds2_features_scaled)
    print(f"DS2测试集评估:")
    print(f"准确率: {accuracy_score(ds2_numeric_labels, svm_test_pred):.4f}")
    print(f"F1分数: {f1_score(ds2_numeric_labels, svm_test_pred, average='macro'):.4f}")
    
    # 评估XGBoost模型
    if xgb_model:
        print("\n=== XGBoost模型评估 ===")
        xgb_test_pred = xgb_model.predict(ds2_features)
        print(f"DS2测试集评估:")
        print(f"准确率: {accuracy_score(ds2_numeric_labels, xgb_test_pred):.4f}")
        print(f"F1分数: {f1_score(ds2_numeric_labels, xgb_test_pred, average='macro'):.4f}")
    
    # 评估LightGBM模型
    if lgbm_model:
        print("\n=== LightGBM模型评估 ===")
        lgbm_test_pred = lgbm_model.predict(ds2_features)
        print(f"DS2测试集评估:")
        print(f"准确率: {accuracy_score(ds2_numeric_labels, lgbm_test_pred):.4f}")
        print(f"F1分数: {f1_score(ds2_numeric_labels, lgbm_test_pred, average='macro'):.4f}")
    
    # 打印最佳模型信息
    print(f"\n=== 最佳模型 ===")
    print(f"最佳模型: {models['best_model_name']}")
    
    print("\n任务完成!")

if __name__ == "__main__":
    main()
