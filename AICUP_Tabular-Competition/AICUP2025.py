import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
import warnings
from collections import Counter
warnings.filterwarnings('ignore')

def extract_features(df):
    feats = {}
    for col in df.columns:
        if col in ['irrelevant', 'index', 'time']:
            continue
        arr = df[col].values
        feats[f'{col}_mean'] = arr.mean()
        feats[f'{col}_std'] = arr.std()
        feats[f'{col}_max'] = arr.max()
        feats[f'{col}_min'] = arr.min()
        feats[f'{col}_median'] = np.median(arr)
        feats[f'{col}_skew'] = pd.Series(arr).skew()
        feats[f'{col}_kurt'] = pd.Series(arr).kurt()
        feats[f'{col}_q25'] = np.percentile(arr, 25)
        feats[f'{col}_q75'] = np.percentile(arr, 75)
        feats[f'{col}_diffmaxmin'] = arr.max() - arr.min()
        # 新增
        feats[f'{col}_mean_first5'] = arr[:5].mean()
        feats[f'{col}_mean_last5'] = arr[-5:].mean()
        feats[f'{col}_diff_first_last'] = arr[0] - arr[-1]
        feats[f'{col}_max_pos'] = np.argmax(arr)
        feats[f'{col}_min_pos'] = np.argmin(arr)
        feats[f'{col}_sum'] = arr.sum()
        # 差分特徵
        diff = np.diff(arr)
        feats[f'{col}_diff_mean'] = diff.mean()
        feats[f'{col}_diff_std'] = diff.std()
    return feats

# 收集訓練資料（只保留27筆）
info = pd.read_csv('train_info.csv')
target_mask = ['gender', 'hold racket handed', 'play years', 'level']
datapath = './tabular_data_train'
datalist = sorted(list(Path(datapath).glob('**/*.csv')), key=lambda x: int(Path(x).stem))

x_all_feats, y_all, groups = [], [], []
for file in datalist:
    unique_id = int(Path(file).stem)
    row = info[info['unique_id'] == unique_id]
    if row.empty: continue
    data = pd.read_csv(file)
    if len(data) != 27:
        print(f"Skip {file}, rows: {len(data)}")
        continue
    feats = extract_features(data)
    player_id = row['player_id'].iloc[0]
    target = row[target_mask].iloc[0]
    x_all_feats.append(feats)
    y_all.append(target)
    groups.append(player_id)

x_all_fe = pd.DataFrame(x_all_feats)
y_all_df = pd.DataFrame(y_all, columns=target_mask)
groups = np.array(groups)
assert x_all_fe.shape[0] == y_all_df.shape[0] == len(groups), f"Train資料長度不一致: {x_all_fe.shape[0]}, {y_all_df.shape[0]}, {len(groups)}"

scaler = MinMaxScaler()
x_all_scaled = scaler.fit_transform(x_all_fe)

# 處理預測資料（只保留27筆）
predict_datalist = sorted(list(Path('./tabular_data_test').glob('**/*.csv')), key=lambda x: int(Path(x).stem))
x_predict_feats, test_unique_ids = [], []
for file in predict_datalist:
    unique_id = int(Path(file).stem)
    data = pd.read_csv(file)
    if len(data) != 27:
        print(f"Skip test {file}, rows: {len(data)}")
        continue
    feats = extract_features(data)
    x_predict_feats.append(feats)
    test_unique_ids.append(unique_id)
x_predict_fe = pd.DataFrame(x_predict_feats)
x_predict_scaled = scaler.transform(x_predict_fe)

def round_and_normalize_probs(probs):
    probs = np.maximum(probs, 0)  # clip負值
    row_sums = probs.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    normed = probs / row_sums
    return np.round(normed, 4)


def fit_predict_classifier(X, y, groups, task_type, X_pred, n_classes=None):
    if task_type == "binary":
        model = LGBMClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    else:
        model = LGBMClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    aucs = []
    oof_pred = np.zeros((X.shape[0], n_classes)) if n_classes else np.zeros(X.shape[0])
    for fold, (train_idx, valid_idx) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        # 檢查這個 fold 的標籤分布
        y_val = y[valid_idx]
        print(f"Fold {fold} valid set label distribution: {Counter(y_val)}")
        X_tr, X_val = X[train_idx], X[valid_idx]
        y_tr = y[train_idx]
        model.fit(X_tr, y_tr)
        if task_type == "binary":
            pred_val = model.predict_proba(X_val)[:,1]
            if len(np.unique(y_val)) < 2:
                print(f"Fold {fold} only has one class, skip AUC.")
                auc = np.nan
            else:
                auc = roc_auc_score(y_val, pred_val)
            oof_pred[valid_idx] = pred_val
        else:
            pred_val = model.predict_proba(X_val)
            y_val_dummy = pd.get_dummies(y_val)
            for col in range(pred_val.shape[1]):
                if col not in y_val_dummy.columns:
                    y_val_dummy[col] = 0
            y_val_dummy = y_val_dummy[[i for i in range(pred_val.shape[1])]]
            if len(np.unique(y_val)) < 2:
                print(f"Fold {fold} only has one class, skip AUC.")
                auc = np.nan
            else:
                auc = roc_auc_score(y_val_dummy, pred_val, average='micro', multi_class='ovr')
            oof_pred[valid_idx] = pred_val
        aucs.append(auc)
    model.fit(X, y)
    pred_test = model.predict_proba(X_pred)
    return pred_test, np.nanmean(aucs)

label_encoders, y_encoded = {}, {}
for col in target_mask:
    label_encoders[col] = LabelEncoder()
    y_encoded[col] = label_encoders[col].fit_transform(y_all_df[col])

X, X_pred = x_all_scaled, x_predict_scaled
final_results, scores = {}, []

y = y_encoded['gender']
pred_gender, auc_gender = fit_predict_classifier(X, y, groups, "binary", X_pred)
final_results['gender'] = np.round(pred_gender[:,1], 4)
scores.append(auc_gender)

y = y_encoded['hold racket handed']
pred_hold, auc_hold = fit_predict_classifier(X, y, groups, "binary", X_pred)
final_results['hold'] = np.round(pred_hold[:,1], 4)
scores.append(auc_hold)

y = y_encoded['play years']
pred_years, auc_years = fit_predict_classifier(X, y, groups, "multi", X_pred, n_classes=3)
final_results['years'] = round_and_normalize_probs(pred_years)
scores.append(auc_years)

y = y_encoded['level']
pred_level, auc_level = fit_predict_classifier(X, y, groups, "multi", X_pred, n_classes=4)
final_results['level'] = round_and_normalize_probs(pred_level)
scores.append(auc_level)

print(f'AUC (gender): {auc_gender:.3f}, (hold): {auc_hold:.3f}, (years): {auc_years:.3f}, (level): {auc_level:.3f}')
print(f'Final Score: {np.mean(scores):.3f}')

# 檢查多分類總和是否為1
for name in ['years', 'level']:
    s = np.abs(final_results[name].sum(axis=1) - 1)
    print(f'{name} max abs(sum-1):', s.max())

# 輸出CSV
ids_df = pd.read_csv('sample_submission.csv')
id_map = {int(id_): i for i, id_ in enumerate(ids_df['unique_id'])}
data = []
for idx, unique_id in enumerate(test_unique_ids):
    row = {
        "unique_id": unique_id,
        "gender": final_results['gender'][idx],
        "hold racket handed": final_results['hold'][idx],
        "play years_0": final_results['years'][idx][0],
        "play years_1": final_results['years'][idx][1],
        "play years_2": final_results['years'][idx][2],
        "level_2": final_results['level'][idx][0],
        "level_3": final_results['level'][idx][1],
        "level_4": final_results['level'][idx][2],
        "level_5": final_results['level'][idx][3],
    }
    data.append(row)
df = pd.DataFrame(data)
df.to_csv("aicup8.csv", index=False, encoding="utf-8")