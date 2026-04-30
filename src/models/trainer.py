import sys
import os
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# 添加src目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def optimize_xgboost(X_train, y_train, class_weight_dict, n_trials=30):
    """
    使用Optuna优化XGBoost超参数
    
    参数:
        X_train: 训练特征
        y_train: 训练标签
        class_weight_dict: 类别权重
        n_trials: 优化迭代次数
    
    返回:
        best_params: 最优参数
        best_model: 训练好的最优模型
    """
    try:
        import optuna
        from xgboost import XGBClassifier
        
        # 禁用Optuna日志
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
                'gamma': trial.suggest_float('gamma', 0, 0.5),
                'random_state': 42,
                'use_label_encoder': False,
                'eval_metric': 'mlogloss'
            }
            
            # 处理类别权重
            if class_weight_dict:
                # 创建样本权重
                sample_weights = np.array([class_weight_dict.get(y, 1.0) for y in y_train])
                model = XGBClassifier(**params)
                # 使用交叉验证评估
                scores = cross_val_score(
                    model, X_train, y_train, 
                    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                    scoring=make_scorer(f1_score, average='macro'),
                    fit_params={'sample_weight': sample_weights}
                )
            else:
                model = XGBClassifier(**params)
                scores = cross_val_score(
                    model, X_train, y_train,
                    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                    scoring=make_scorer(f1_score, average='macro')
                )
            
            return scores.mean()
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        best_params = study.best_params
        best_params['random_state'] = 42
        best_params['use_label_encoder'] = False
        best_params['eval_metric'] = 'mlogloss'
        
        # 使用最优参数训练最终模型
        best_model = XGBClassifier(**best_params)
        if class_weight_dict:
            sample_weights = np.array([class_weight_dict.get(y, 1.0) for y in y_train])
            best_model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            best_model.fit(X_train, y_train)
        
        print(f"XGBoost最优参数: {best_params}")
        print(f"XGBoost最优验证F1: {study.best_value:.4f}")
        
        return best_params, best_model
        
    except ImportError:
        print("Optuna未安装，使用默认参数训练XGBoost")
        from xgboost import XGBClassifier
        model = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric='mlogloss'
        )
        if class_weight_dict:
            sample_weights = np.array([class_weight_dict.get(y, 1.0) for y in y_train])
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)
        return {}, model

def optimize_lightgbm(X_train, y_train, class_weight_dict, n_trials=30):
    """
    使用Optuna优化LightGBM超参数
    
    参数:
        X_train: 训练特征
        y_train: 训练标签
        class_weight_dict: 类别权重
        n_trials: 优化迭代次数
    
    返回:
        best_params: 最优参数
        best_model: 训练好的最优模型
    """
    try:
        import optuna
        from lightgbm import LGBMClassifier
        
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'random_state': 42,
                'verbose': -1
            }
            
            model = LGBMClassifier(**params)
            
            if class_weight_dict:
                sample_weights = np.array([class_weight_dict.get(y, 1.0) for y in y_train])
                scores = cross_val_score(
                    model, X_train, y_train,
                    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                    scoring=make_scorer(f1_score, average='macro'),
                    fit_params={'sample_weight': sample_weights}
                )
            else:
                scores = cross_val_score(
                    model, X_train, y_train,
                    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                    scoring=make_scorer(f1_score, average='macro')
                )
            
            return scores.mean()
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        best_params = study.best_params
        best_params['random_state'] = 42
        best_params['verbose'] = -1
        
        best_model = LGBMClassifier(**best_params)
        if class_weight_dict:
            sample_weights = np.array([class_weight_dict.get(y, 1.0) for y in y_train])
            best_model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            best_model.fit(X_train, y_train)
        
        print(f"LightGBM最优参数: {best_params}")
        print(f"LightGBM最优验证F1: {study.best_value:.4f}")
        
        return best_params, best_model
        
    except ImportError:
        print("Optuna未安装，使用默认参数训练LightGBM")
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, verbose=-1
        )
        if class_weight_dict:
            sample_weights = np.array([class_weight_dict.get(y, 1.0) for y in y_train])
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)
        return {}, model

def train_models(features, labels, use_optuna=True, n_trials=30):
    """
    训练分类模型（XGBoost和LightGBM），支持超参数调优
    
    参数:
        features: 特征矩阵
        labels: 标签数组（字符串形式：'N', 'V', 'A'）
        use_optuna: 是否使用Optuna进行超参数调优
        n_trials: Optuna优化迭代次数
    
    返回:
        models: 训练好的模型字典
    """
    # 将字符串标签转换为数字标签
    label_map = {'N': 0, 'V': 1, 'A': 2}
    numeric_labels = np.array([label_map[label] for label in labels])
    
    # 划分训练集和测试集
    unique, counts = np.unique(numeric_labels, return_counts=True)
    class_counts = dict(zip(unique, counts))
    use_stratify = all(count >= 2 for count in class_counts.values())
    
    if use_stratify:
        X_train, X_test, y_train, y_test = train_test_split(
            features, numeric_labels, test_size=0.2, random_state=42, stratify=numeric_labels
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            features, numeric_labels, test_size=0.2, random_state=42
        )
    
    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")
    print(f"类别分布: {np.bincount(numeric_labels)}")
    
    # 计算类别权重
    class_weights = compute_class_weight(
        class_weight='balanced', classes=np.unique(numeric_labels), y=numeric_labels
    )
    class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    print(f"类别权重: {class_weight_dict}")
    
    # 特征标准化
    print("正在标准化特征...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 训练XGBoost模型
    print("正在训练XGBoost模型...")
    try:
        if use_optuna:
            xgb_params, xgb_model = optimize_xgboost(X_train, y_train, class_weight_dict, n_trials)
        else:
            from xgboost import XGBClassifier
            xgb_model = XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                class_weight=class_weight_dict, random_state=42,
                use_label_encoder=False, eval_metric='mlogloss'
            )
            xgb_model.fit(X_train, y_train)
            xgb_params = {}
        print("XGBoost模型训练完成")
    except ImportError:
        print("XGBoost库未安装，跳过XGBoost模型训练")
        xgb_model = None
        xgb_params = {}
    
    # 训练LightGBM模型
    print("正在训练LightGBM模型...")
    try:
        if use_optuna:
            lgbm_params, lgbm_model = optimize_lightgbm(X_train, y_train, class_weight_dict, n_trials)
        else:
            from lightgbm import LGBMClassifier
            lgbm_model = LGBMClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                class_weight=class_weight_dict, random_state=42, verbose=-1
            )
            lgbm_model.fit(X_train, y_train)
            lgbm_params = {}
        print("LightGBM模型训练完成")
    except ImportError:
        print("LightGBM库未安装，跳过LightGBM模型训练")
        lgbm_model = None
        lgbm_params = {}
    
    # 模型评估
    model_results = {}
    
    if xgb_model:
        xgb_pred = xgb_model.predict(X_test)
        xgb_accuracy = accuracy_score(y_test, xgb_pred)
        xgb_f1 = f1_score(y_test, xgb_pred, average='macro')
        model_results['xgboost'] = {'accuracy': xgb_accuracy, 'f1': xgb_f1}
    
    if lgbm_model:
        lgbm_pred = lgbm_model.predict(X_test)
        lgbm_accuracy = accuracy_score(y_test, lgbm_pred)
        lgbm_f1 = f1_score(y_test, lgbm_pred, average='macro')
        model_results['lightgbm'] = {'accuracy': lgbm_accuracy, 'f1': lgbm_f1}
    
    # 选择最佳模型
    best_model = None
    best_model_name = None
    best_f1 = -1
    
    for model_name, results in model_results.items():
        if results['f1'] > best_f1:
            best_f1 = results['f1']
            best_model_name = model_name
    
    if best_model_name == 'xgboost' and xgb_model:
        best_model = xgb_model
    elif best_model_name == 'lightgbm' and lgbm_model:
        best_model = lgbm_model
    else:
        best_model = None
        best_model_name = 'none'
    
    # 返回训练好的模型和标准化器
    models = {
        'xgboost': xgb_model,
        'lightgbm': lgbm_model,
        'best_model': best_model,
        'best_model_name': best_model_name,
        'scaler': scaler,
        'X_test': X_test,
        'X_test_scaled': X_test_scaled,
        'y_test': y_test,
        'xgb_params': xgb_params,
        'lgbm_params': lgbm_params
    }
    
    print("\n模型初始化完成!")
    return models


# ==================== 类别不平衡处理函数 ====================

def apply_smote(X, y, random_state=42):
    """SMOTE过采样：在特征空间插值生成少数类样本"""
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=random_state, k_neighbors=min(5, min(np.bincount(y)) - 1))
        X_res, y_res = smote.fit_resample(X, y)
        unique, counts = np.unique(y_res, return_counts=True)
        print(f"  SMOTE后类别分布: {dict(zip(unique, counts))}")
        return X_res, y_res
    except ImportError:
        print("  [跳过] imbalanced-learn未安装")
        return X, y


def apply_smote_enn(X, y, random_state=42):
    """SMOTE-ENN：过采样后用Edited Nearest Neighbours清洗模糊样本"""
    try:
        from imblearn.combine import SMOTEENN
        smote_enn = SMOTEENN(random_state=random_state)
        X_res, y_res = smote_enn.fit_resample(X, y)
        unique, counts = np.unique(y_res, return_counts=True)
        print(f"  SMOTE-ENN后类别分布: {dict(zip(unique, counts))}")
        return X_res, y_res
    except ImportError:
        print("  [跳过] imbalanced-learn未安装")
        return X, y


def _optimize_thresholds_per_class(proba, y_true, n_classes=3):
    """为每个类别搜索最优决策阈值（最大化该类F1）"""
    thresholds = []
    for c in range(n_classes):
        best_f1, best_t = 0, 0.5
        y_binary = (y_true == c).astype(int)
        for t in np.arange(0.05, 0.95, 0.05):
            y_pred = (proba[:, c] >= t).astype(int)
            if y_binary.sum() == 0:  # 该类别无样本
                best_t = 0.5
                break
            f1 = f1_score(y_binary, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds.append(best_t)
    return thresholds


def _predict_with_thresholds(proba, thresholds):
    """使用自定义阈值预测：
    - 某类概率超过阈值则候选
    - 无候选时取argmax，有候选时取候选者中概率最大者
    """
    thresholds = np.array(thresholds)
    preds = np.full(proba.shape[0], -1, dtype=int)
    for i in range(proba.shape[0]):
        above = np.where(proba[i] >= thresholds)[0]
        if len(above) == 0:
            preds[i] = np.argmax(proba[i])
        elif len(above) == 1:
            preds[i] = above[0]
        else:
            preds[i] = above[np.argmax(proba[i, above])]
    return preds


def run_imbalance_comparison(X_train, y_train_str, X_test, y_test_str, n_classes=3):
    """运行类别不平衡处理策略对比实验

    对比5种策略在XGBoost上的表现，输出每类Precision/Recall/F1和宏平均F1。

    参数:
        X_train: 训练集特征矩阵
        y_train_str: 训练集标签（字符串列表: 'N', 'V', 'A'）
        X_test: 测试集特征矩阵
        y_test_str: 测试集标签（字符串列表）
        n_classes: 类别数

    返回:
        results: 各策略的评估结果字典
    """
    from sklearn.metrics import classification_report
    from xgboost import XGBClassifier

    label_map = {'N': 0, 'V': 1, 'A': 2}
    y_train = np.array([label_map[l] for l in y_train_str])
    y_test = np.array([label_map[l] for l in y_test_str])

    strategies = [
        ('baseline',            None,         None,        False),
        ('class_weight',        None,         'balanced',  False),
        ('SMOTE',               'smote',      None,        False),
        ('SMOTE-ENN',           'smote_enn',  None,        False),
        ('SMOTE-ENN+阈值调优',  'smote_enn',  None,        True),
    ]

    results = {}

    for name, resample_method, cw_method, tune_thresh in strategies:
        print(f"\n{'='*60}")
        print(f"  [{name}]")
        print(f"{'='*60}")

        # 1. 重采样
        if resample_method == 'smote':
            X_res, y_res = apply_smote(X_train, y_train)
        elif resample_method == 'smote_enn':
            X_res, y_res = apply_smote_enn(X_train, y_train)
        else:
            X_res, y_res = X_train, y_train

        # 2. 类别权重
        cw_dict = None
        if cw_method == 'balanced':
            cw_arr = compute_class_weight('balanced', classes=np.unique(y_res), y=y_res)
            cw_dict = {i: cw_arr[i] for i in range(len(cw_arr))}

        # 3. 训练XGBoost（固定参数保证公平对比）
        xgb = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric='mlogloss'
        )
        if cw_dict:
            sw = np.array([cw_dict[y] for y in y_res])
            xgb.fit(X_res, y_res, sample_weight=sw)
        else:
            xgb.fit(X_res, y_res)

        # 4. 预测
        if tune_thresh:
            proba_train = xgb.predict_proba(X_res)
            thresholds = _optimize_thresholds_per_class(proba_train, y_res, n_classes)
            print(f"  各类最优阈值: N={thresholds[0]:.2f} V={thresholds[1]:.2f} A={thresholds[2]:.2f}")
            proba_test = xgb.predict_proba(X_test)
            preds = _predict_with_thresholds(proba_test, thresholds)
        else:
            preds = xgb.predict(X_test)

        # 5. 计算指标
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average='macro')
        report = classification_report(y_test, preds, target_names=['N', 'V', 'A'],
                                       output_dict=True, zero_division=0)

        results[name] = {
            'accuracy': acc,
            'macro_f1': macro_f1,
            'N': {'precision': report['N']['precision'], 'recall': report['N']['recall'],
                  'f1': report['N']['f1-score']},
            'V': {'precision': report['V']['precision'], 'recall': report['V']['recall'],
                  'f1': report['V']['f1-score']},
            'A': {'precision': report['A']['precision'], 'recall': report['A']['recall'],
                  'f1': report['A']['f1-score']},
        }

        print(f"  Acc={acc:.4f}  Macro-F1={macro_f1:.4f}")
        print(f"  N: P={report['N']['precision']:.3f} R={report['N']['recall']:.3f} F1={report['N']['f1-score']:.3f}")
        print(f"  V: P={report['V']['precision']:.3f} R={report['V']['recall']:.3f} F1={report['V']['f1-score']:.3f}")
        print(f"  A: P={report['A']['precision']:.3f} R={report['A']['recall']:.3f} F1={report['A']['f1-score']:.3f}")

    return results
