"""
3.2 逻辑回归实验 - Breast Cancer Wisconsin 数据集
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

# ─────────────────────────────────────────
# 1. 加载数据
# ─────────────────────────────────────────
df = pd.read_csv('data/breast_cancer/breast_cancer.csv')
X = df.drop(columns='target').values
y = df['target'].values
feature_names = df.drop(columns='target').columns.tolist()

print("=" * 60)
print("数据集概览")
print(f"  样本数: {X.shape[0]}，特征数: {X.shape[1]}")
print(f"  恶性(0): {(y==0).sum()}，良性(1): {(y==1).sum()}")
print("=" * 60)


def evaluate(y_true, y_pred):
    return {
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1':        f1_score(y_true, y_pred, zero_division=0),
    }


def print_metrics(metrics, label=""):
    if label:
        print(f"  [{label}]")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}")


# ─────────────────────────────────────────
# 2. 五折交叉验证（标准化 + 默认参数）
# ─────────────────────────────────────────
print("\n【2. 五折交叉验证（标准化，C=1.0，solver=lbfgs）】")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': []}

for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_val = sc.transform(X_val)
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    model.fit(X_tr, y_tr)
    m = evaluate(y_val, model.predict(X_val))
    for k in cv_results:
        cv_results[k].append(m[k])
    print(f"  Fold {fold}: Acc={m['Accuracy']:.4f}  P={m['Precision']:.4f}"
          f"  R={m['Recall']:.4f}  F1={m['F1']:.4f}")

print("  " + "-" * 55)
print(f"  均值:   Acc={np.mean(cv_results['Accuracy']):.4f}  P={np.mean(cv_results['Precision']):.4f}"
      f"  R={np.mean(cv_results['Recall']):.4f}  F1={np.mean(cv_results['F1']):.4f}")
print(f"  标准差: Acc={np.std(cv_results['Accuracy']):.4f}  P={np.std(cv_results['Precision']):.4f}"
      f"  R={np.std(cv_results['Recall']):.4f}  F1={np.std(cv_results['F1']):.4f}")


# ─────────────────────────────────────────
# 3. 不同参数设置对比（C值 / solver / 是否标准化）
# ─────────────────────────────────────────
print("\n【3. 不同参数设置对比（5折CV均值）】")
configs = [
    # (C,    solver,    scaler, 标签)
    (0.01,  'lbfgs',   True,  'C=0.01, 标准化'),
    (0.1,   'lbfgs',   True,  'C=0.1,  标准化'),
    (1.0,   'lbfgs',   True,  'C=1.0,  标准化 ← 基准'),
    (10.0,  'lbfgs',   True,  'C=10,   标准化'),
    (100.0, 'lbfgs',   True,  'C=100,  标准化'),
    (1.0,   'liblinear', True, 'C=1.0,  liblinear'),
    (1.0,   'saga',    True,  'C=1.0,  saga'),
    (1.0,   'lbfgs',   False, 'C=1.0,  不标准化'),
]

param_rows = []
header = f"  {'参数设置':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}"
print(header)
print("  " + "-" * (len(header) - 2))

for C, solver, use_scaler, label in configs:
    accs, precs, recs, f1s = [], [], [], []
    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        if use_scaler:
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_tr)
            X_val = sc.transform(X_val)
        m = LogisticRegression(C=C, solver=solver, max_iter=5000, random_state=42)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_val)
        accs.append(accuracy_score(y_val, pred))
        precs.append(precision_score(y_val, pred, zero_division=0))
        recs.append(recall_score(y_val, pred, zero_division=0))
        f1s.append(f1_score(y_val, pred, zero_division=0))
    row = {
        'label': label, 'Accuracy': np.mean(accs),
        'Precision': np.mean(precs), 'Recall': np.mean(recs), 'F1': np.mean(f1s)
    }
    param_rows.append(row)
    print(f"  {label:<22} {np.mean(accs):>10.4f} {np.mean(precs):>10.4f}"
          f" {np.mean(recs):>10.4f} {np.mean(f1s):>10.4f}")


# ─────────────────────────────────────────
# 4. 最终模型：80%训练，输出混淆矩阵 & 系数
# ─────────────────────────────────────────
print("\n【4. 最终模型评估（test_size=0.2, random_state=42）】")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler()
X_train_s = sc.fit_transform(X_train)
X_test_s  = sc.transform(X_test)

final_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
final_model.fit(X_train_s, y_train)
y_pred = final_model.predict(X_test_s)

final_met = evaluate(y_test, y_pred)
print_metrics(final_met, "测试集")

cm = confusion_matrix(y_test, y_pred)
print(f"\n  混淆矩阵:")
print(f"              预测恶性  预测良性")
print(f"  实际恶性      {cm[0,0]:>4}      {cm[0,1]:>4}")
print(f"  实际良性      {cm[1,0]:>4}      {cm[1,1]:>4}")
print(f"\n  TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")


# ─────────────────────────────────────────
# 5. 特征重要性（系数绝对值）
# ─────────────────────────────────────────
print("\n【5. 特征重要性（系数绝对值，Top 10）】")
coef = final_model.coef_[0]
coef_df = pd.DataFrame({
    'feature': feature_names,
    'coefficient': coef,
    'abs_coef': np.abs(coef)
}).sort_values('abs_coef', ascending=False)

print(f"  {'特征':<30} {'系数':>10} {'|系数|':>10}")
print("  " + "-" * 53)
for _, row in coef_df.head(10).iterrows():
    direction = "↑恶性" if row['coefficient'] < 0 else "↑良性"
    print(f"  {row['feature']:<30} {row['coefficient']:>10.4f} {row['abs_coef']:>10.4f}  {direction}")


# ─────────────────────────────────────────
# 6. 可视化
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 图1: 混淆矩阵
ax = axes[0]
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Malignant(0)', 'Benign(1)'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title(f'Confusion Matrix\nAccuracy={final_met["Accuracy"]:.4f}  F1={final_met["F1"]:.4f}')

# 图2: C值对Accuracy和F1的影响
ax = axes[1]
C_vals = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
c_accs, c_f1s = [], []
for C in C_vals:
    accs, f1s = [], []
    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        sc2 = StandardScaler()
        X_tr = sc2.fit_transform(X_tr)
        X_val = sc2.transform(X_val)
        m = LogisticRegression(C=C, max_iter=5000, random_state=42)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_val)
        accs.append(accuracy_score(y_val, pred))
        f1s.append(f1_score(y_val, pred, zero_division=0))
    c_accs.append(np.mean(accs))
    c_f1s.append(np.mean(f1s))
ax.semilogx(C_vals, c_accs, 'o-', label='Accuracy', color='steelblue')
ax.semilogx(C_vals, c_f1s, 's--', label='F1', color='tomato')
ax.set_xlabel('C (log scale)')
ax.set_ylabel('Score')
ax.set_title('Effect of C on Performance\n(5-fold CV)')
ax.legend()
ax.grid(True, alpha=0.3)

# 图3: Top10特征系数
ax = axes[2]
top10 = coef_df.head(10)
colors = ['tomato' if c < 0 else 'steelblue' for c in top10['coefficient']]
ax.barh(top10['feature'], top10['coefficient'], color=colors)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Coefficient')
ax.set_title('Top 10 Feature Coefficients\n(neg=Malignant, pos=Benign)')
ax.invert_yaxis()

plt.tight_layout()
plt.savefig('task3_2_results.png', dpi=150, bbox_inches='tight')
print("\n图像已保存：task3_2_results.png")

# ─────────────────────────────────────────
# 7. 保存结果到 Excel
# ─────────────────────────────────────────
# 5折CV逐折结果
fold_data = []
for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    sc_ = StandardScaler(); X_tr = sc_.fit_transform(X_tr); X_val = sc_.transform(X_val)
    m = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_tr, y_tr)
    met = evaluate(y_val, m.predict(X_val))
    fold_data.append({'折次': f'Fold {fold}', **{k: round(v, 4) for k, v in met.items()}})
fold_df = pd.DataFrame(fold_data)
fold_df.loc[len(fold_df)] = {
    '折次':      '均值',
    'Accuracy':  round(fold_df['Accuracy'].mean(), 4),
    'Precision': round(fold_df['Precision'].mean(), 4),
    'Recall':    round(fold_df['Recall'].mean(), 4),
    'F1':        round(fold_df['F1'].mean(), 4),
}

# 参数对比汇总
param_df = pd.DataFrame([
    {'参数设置': r['label'], 'Accuracy': round(r['Accuracy'], 4),
     'Precision': round(r['Precision'], 4), 'Recall': round(r['Recall'], 4),
     'F1': round(r['F1'], 4)}
    for r in param_rows
])

# 混淆矩阵
cm_df = pd.DataFrame(cm,
    index=['实际恶性(0)', '实际良性(1)'],
    columns=['预测恶性(0)', '预测良性(1)'])

# 特征系数Top10
coef_out = coef_df.head(10)[['feature', 'coefficient']].copy()
coef_out.columns = ['特征', '系数']
coef_out['系数'] = coef_out['系数'].round(4)

with pd.ExcelWriter('task3_2_results.xlsx', engine='openpyxl') as writer:
    fold_df.to_excel(writer,  sheet_name='5折CV逐折结果',  index=False)
    param_df.to_excel(writer, sheet_name='参数对比',        index=False)
    cm_df.to_excel(writer,    sheet_name='混淆矩阵')
    coef_out.to_excel(writer, sheet_name='Top10特征系数',   index=False)

print("结果数据已保存：task3_2_results.xlsx（4个sheet）")
print("\n完成！")
