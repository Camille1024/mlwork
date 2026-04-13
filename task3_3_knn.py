"""
3.3 KNN 实验 - 回归（Diabetes）+ 分类（Breast Cancer）
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

kf = KFold(n_splits=5, shuffle=True, random_state=42)


def reg_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {'MSE': mse, 'RMSE': np.sqrt(mse),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R²':  r2_score(y_true, y_pred)}


def cls_metrics(y_true, y_pred):
    return {
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1':        f1_score(y_true, y_pred, zero_division=0),
    }


def cv_reg(X, y, model_fn, scaler=False):
    rows = []
    for fold, (tr, val) in enumerate(kf.split(X), 1):
        X_tr, X_val = X[tr], X[val]
        y_tr, y_val = y[tr], y[val]
        if scaler:
            sc = StandardScaler(); X_tr = sc.fit_transform(X_tr); X_val = sc.transform(X_val)
        m = model_fn(); m.fit(X_tr, y_tr)
        rows.append(reg_metrics(y_val, m.predict(X_val)))
    return {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in rows[0]}


def cv_cls(X, y, model_fn, scaler=True):
    rows = []
    for fold, (tr, val) in enumerate(kf.split(X), 1):
        X_tr, X_val = X[tr], X[val]
        y_tr, y_val = y[tr], y[val]
        if scaler:
            sc = StandardScaler(); X_tr = sc.fit_transform(X_tr); X_val = sc.transform(X_val)
        m = model_fn(); m.fit(X_tr, y_tr)
        rows.append(cls_metrics(y_val, m.predict(X_val)))
    return {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in rows[0]}


# ══════════════════════════════════════════════════
# 一、KNN 回归（Diabetes 数据集）
# ══════════════════════════════════════════════════
df_d = pd.read_csv('data/diabetes/diabetes.csv')
X_d = df_d.drop(columns='target').values
y_d = df_d['target'].values

print("=" * 70)
print("KNN 回归 - Diabetes 数据集")
print("=" * 70)

# ── 1. 不同k值 & 权重 & 是否标准化（5折CV）──
print("\n【1. 不同参数设置（5折CV均值）】")
reg_configs = [
    (3,  'uniform',  False),
    (5,  'uniform',  False),
    (8,  'uniform',  False),
    (10, 'uniform',  False),
    (3,  'distance', False),
    (5,  'distance', False),
    (8,  'distance', False),
    (10, 'distance', False),
    (5,  'uniform',  True),
    (5,  'distance', True),
    (8,  'distance', True),
]

print(f"  {'k':>4} {'weights':<10} {'scaler':<8} {'MSE':>10} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
print("  " + "-" * 65)
reg_rows = []
for k, w, sc in reg_configs:
    res = cv_reg(X_d, y_d, lambda k=k, w=w: KNeighborsRegressor(n_neighbors=k, weights=w), scaler=sc)
    label = f"k={k}, {w}, {'标准化' if sc else '不标准化'}"
    reg_rows.append({'label': label, **{key: res[key][0] for key in res}})
    print(f"  {k:>4} {w:<10} {'是' if sc else '否':<8}"
          f" {res['MSE'][0]:>10.2f} {res['RMSE'][0]:>10.2f}"
          f" {res['MAE'][0]:>10.2f} {res['R²'][0]:>8.4f}")

# ── 2. 与线性回归对比 ──
print("\n【2. KNN回归 vs 线性回归（最优配置）】")
from sklearn.linear_model import LinearRegression
lr_res = cv_reg(X_d, y_d, LinearRegression, scaler=False)
best_knn = max(reg_rows, key=lambda x: x['R²'])
print(f"  {'模型':<25} {'MSE':>10} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
print("  " + "-" * 58)
print(f"  {'线性回归':<25} {lr_res['MSE'][0]:>10.2f} {lr_res['RMSE'][0]:>10.2f}"
      f" {lr_res['MAE'][0]:>10.2f} {lr_res['R²'][0]:>8.4f}")
print(f"  {best_knn['label']:<25} {best_knn['MSE']:>10.2f} {best_knn['RMSE']:>10.2f}"
      f" {best_knn['MAE']:>10.2f} {best_knn['R²']:>8.4f}")

# ── 3. 详细5折结果（最优KNN配置）──
best_cfg = max([(k,w,sc) for k,w,sc in reg_configs],
               key=lambda x: cv_reg(X_d, y_d,
                   lambda k=x[0],w=x[1]: KNeighborsRegressor(n_neighbors=k,weights=w),
                   scaler=x[2])['R²'][0])
bk, bw, bsc = best_cfg
print(f"\n【3. 最优KNN回归五折详细结果（k={bk}, weights={bw}, 标准化={'是' if bsc else '否'}）】")
for fold, (tr, val) in enumerate(kf.split(X_d), 1):
    X_tr, X_val = X_d[tr], X_d[val]
    y_tr, y_val = y_d[tr], y_d[val]
    if bsc:
        sc2 = StandardScaler(); X_tr = sc2.fit_transform(X_tr); X_val = sc2.transform(X_val)
    m = KNeighborsRegressor(n_neighbors=bk, weights=bw); m.fit(X_tr, y_tr)
    met = reg_metrics(y_val, m.predict(X_val))
    print(f"  Fold {fold}: MSE={met['MSE']:.2f}  RMSE={met['RMSE']:.2f}"
          f"  MAE={met['MAE']:.2f}  R²={met['R²']:.4f}")


# ══════════════════════════════════════════════════
# 二、KNN 分类（Breast Cancer 数据集）
# ══════════════════════════════════════════════════
df_c = pd.read_csv('data/breast_cancer/breast_cancer.csv')
X_c = df_c.drop(columns='target').values
y_c = df_c['target'].values

print("\n" + "=" * 70)
print("KNN 分类 - Breast Cancer 数据集")
print("=" * 70)

# ── 1. 不同k值 & 权重 & 是否标准化（5折CV）──
print("\n【1. 不同参数设置（5折CV均值）】")
cls_configs = [
    (3,  'uniform',  False),
    (5,  'uniform',  False),
    (8,  'uniform',  False),
    (10, 'uniform',  False),
    (3,  'uniform',  True),
    (5,  'uniform',  True),
    (8,  'uniform',  True),
    (10, 'uniform',  True),
    (3,  'distance', True),
    (5,  'distance', True),
    (8,  'distance', True),
    (10, 'distance', True),
]

print(f"  {'k':>4} {'weights':<10} {'scaler':<8} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>8}")
print("  " + "-" * 68)
cls_rows = []
for k, w, sc in cls_configs:
    res = cv_cls(X_c, y_c, lambda k=k, w=w: KNeighborsClassifier(n_neighbors=k, weights=w), scaler=sc)
    label = f"k={k}, {w}, {'标准化' if sc else '不标准化'}"
    cls_rows.append({'label': label, **{key: res[key][0] for key in res}})
    print(f"  {k:>4} {w:<10} {'是' if sc else '否':<8}"
          f" {res['Accuracy'][0]:>10.4f} {res['Precision'][0]:>10.4f}"
          f" {res['Recall'][0]:>10.4f} {res['F1'][0]:>8.4f}")

# ── 2. 与逻辑回归对比 ──
print("\n【2. KNN分类 vs 逻辑回归（最优配置）】")
from sklearn.linear_model import LogisticRegression
lr_cls_res = cv_cls(X_c, y_c, lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=42), scaler=True)
best_knn_cls = max(cls_rows, key=lambda x: x['F1'])
print(f"  {'模型':<30} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>8}")
print("  " + "-" * 62)
print(f"  {'逻辑回归(C=1.0,标准化)':<30}"
      f" {lr_cls_res['Accuracy'][0]:>10.4f} {lr_cls_res['Precision'][0]:>10.4f}"
      f" {lr_cls_res['Recall'][0]:>10.4f} {lr_cls_res['F1'][0]:>8.4f}")
print(f"  {best_knn_cls['label']:<30}"
      f" {best_knn_cls['Accuracy']:>10.4f} {best_knn_cls['Precision']:>10.4f}"
      f" {best_knn_cls['Recall']:>10.4f} {best_knn_cls['F1']:>8.4f}")

# ── 3. 详细5折结果（最优KNN分类配置）──
best_cls_cfg = max([(k,w,sc) for k,w,sc in cls_configs],
                   key=lambda x: cv_cls(X_c, y_c,
                       lambda k=x[0],w=x[1]: KNeighborsClassifier(n_neighbors=k,weights=w),
                       scaler=x[2])['F1'][0])
bck, bcw, bcsc = best_cls_cfg
print(f"\n【3. 最优KNN分类五折详细结果（k={bck}, weights={bcw}, 标准化={'是' if bcsc else '否'}）】")
for fold, (tr, val) in enumerate(kf.split(X_c), 1):
    X_tr, X_val = X_c[tr], X_c[val]
    y_tr, y_val = y_c[tr], y_c[val]
    if bcsc:
        sc3 = StandardScaler(); X_tr = sc3.fit_transform(X_tr); X_val = sc3.transform(X_val)
    m = KNeighborsClassifier(n_neighbors=bck, weights=bcw); m.fit(X_tr, y_tr)
    met = cls_metrics(y_val, m.predict(X_val))
    print(f"  Fold {fold}: Acc={met['Accuracy']:.4f}  P={met['Precision']:.4f}"
          f"  R={met['Recall']:.4f}  F1={met['F1']:.4f}")


# ══════════════════════════════════════════════════
# 可视化
# ══════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# ── 回归：k值 vs R²（不同weights & 标准化）──
ax = axes[0, 0]
k_vals = [3, 5, 8, 10]
for w, sc, style, color, lbl in [('uniform', False, '-o','steelblue','uniform,no-scale'),
                                   ('distance',False,'--s','tomato',  'distance,no-scale'),
                                   ('distance',True, ':^','green',    'distance,scaled')]:
    r2s = []
    for k in k_vals:
        res = cv_reg(X_d, y_d, lambda k=k, w=w: KNeighborsRegressor(n_neighbors=k, weights=w),
                     scaler=sc)
        r2s.append(res['R²'][0])
    ax.plot(k_vals, r2s, style, color=color, label=lbl)
ax.set_xlabel('k')
ax.set_ylabel('R²')
ax.set_title('KNN Regression: k vs R²')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# ── 回归：True vs Predicted（最优KNN vs 线性回归）──
ax = axes[0, 1]
X_tr, X_te, y_tr, y_te = train_test_split(X_d, y_d, test_size=0.2, random_state=42)
sc_d = StandardScaler()
X_tr_s = sc_d.fit_transform(X_tr); X_te_s = sc_d.transform(X_te)
knn_reg = KNeighborsRegressor(n_neighbors=bk, weights=bw)
knn_reg.fit(X_tr_s if bsc else X_tr, y_tr)
y_pred_knn = knn_reg.predict(X_te_s if bsc else X_te)
lr_reg = LinearRegression().fit(X_tr, y_tr)
y_pred_lr = lr_reg.predict(X_te)
ax.scatter(y_te, y_pred_lr, alpha=0.5, s=30, color='steelblue', label=f'LinearReg R²={r2_score(y_te,y_pred_lr):.3f}')
ax.scatter(y_te, y_pred_knn, alpha=0.5, s=30, color='tomato', marker='^', label=f'KNN R²={r2_score(y_te,y_pred_knn):.3f}')
lim = [20, 360]
ax.plot(lim, lim, 'k--', lw=1)
ax.set_xlabel('True Value'); ax.set_ylabel('Predicted Value')
ax.set_title('Regression: True vs Predicted\n(KNN vs Linear)')
ax.legend(fontsize=8)

# ── 回归：k值 vs RMSE ──
ax = axes[0, 2]
k_range = range(1, 21)
rmse_no_sc, rmse_sc = [], []
for k in k_range:
    r1 = cv_reg(X_d, y_d, lambda k=k: KNeighborsRegressor(n_neighbors=k), scaler=False)
    r2 = cv_reg(X_d, y_d, lambda k=k: KNeighborsRegressor(n_neighbors=k), scaler=True)
    rmse_no_sc.append(r1['RMSE'][0])
    rmse_sc.append(r2['RMSE'][0])
ax.plot(k_range, rmse_no_sc, '-o', ms=4, color='steelblue', label='no-scale')
ax.plot(k_range, rmse_sc, '-s', ms=4, color='tomato', label='scaled')
ax.set_xlabel('k'); ax.set_ylabel('RMSE')
ax.set_title('KNN Regression: k vs RMSE\n(scaled vs no-scale)')
ax.legend(); ax.grid(True, alpha=0.3)

# ── 分类：k值 vs F1（不同weights & 标准化）──
ax = axes[1, 0]
for w, sc, style, color, lbl in [('uniform', False,'-o','steelblue','uniform,no-scale'),
                                   ('uniform', True, '--s','tomato',  'uniform,scaled'),
                                   ('distance',True, ':^','green',    'distance,scaled')]:
    f1s = []
    for k in k_vals:
        res = cv_cls(X_c, y_c, lambda k=k, w=w: KNeighborsClassifier(n_neighbors=k, weights=w),
                     scaler=sc)
        f1s.append(res['F1'][0])
    ax.plot(k_vals, f1s, style, color=color, label=lbl)
ax.set_xlabel('k'); ax.set_ylabel('F1')
ax.set_title('KNN Classification: k vs F1')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# ── 分类：混淆矩阵（最优KNN）──
ax = axes[1, 1]
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X_c, y_c, test_size=0.2, random_state=42, stratify=y_c)
sc_c = StandardScaler()
X_tr_cs = sc_c.fit_transform(X_tr_c); X_te_cs = sc_c.transform(X_te_c)
knn_cls = KNeighborsClassifier(n_neighbors=bck, weights=bcw)
knn_cls.fit(X_tr_cs if bcsc else X_tr_c, y_tr_c)
y_pred_cls = knn_cls.predict(X_te_cs if bcsc else X_te_c)
cm = confusion_matrix(y_te_c, y_pred_cls)
disp = ConfusionMatrixDisplay(cm, display_labels=['Malignant', 'Benign'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title(f'KNN Classification Confusion Matrix\n'
             f'k={bck}, {bcw}, Acc={accuracy_score(y_te_c,y_pred_cls):.4f}')

# ── 分类：KNN vs 逻辑回归 各指标对比 ──
ax = axes[1, 2]
metrics_name = ['Accuracy', 'Precision', 'Recall', 'F1']
lr_vals  = [lr_cls_res[m][0] for m in metrics_name]
knn_vals = [best_knn_cls[m] for m in metrics_name]
x = np.arange(len(metrics_name))
w_bar = 0.35
ax.bar(x - w_bar/2, lr_vals,  w_bar, label='Logistic Regression', color='steelblue', alpha=0.8)
ax.bar(x + w_bar/2, knn_vals, w_bar, label=f'KNN (best)', color='tomato', alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels(metrics_name)
ax.set_ylim(0.90, 1.01); ax.set_ylabel('Score')
ax.set_title('Classification: KNN vs Logistic Regression')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')
for i, (lv, kv) in enumerate(zip(lr_vals, knn_vals)):
    ax.text(i - w_bar/2, lv + 0.001, f'{lv:.4f}', ha='center', fontsize=7)
    ax.text(i + w_bar/2, kv + 0.001, f'{kv:.4f}', ha='center', fontsize=7)

plt.tight_layout()
plt.savefig('task3_3_results.png', dpi=150, bbox_inches='tight')
print("\n图像已保存：task3_3_results.png")

# ══════════════════════════════════════════════════
# 保存结果数据到 Excel
# ══════════════════════════════════════════════════

# ── KNN 回归：参数对比汇总表 ──
reg_summary = pd.DataFrame(reg_rows)[['label', 'MSE', 'RMSE', 'MAE', 'R²']]
reg_summary.columns = ['参数设置', 'MSE', 'RMSE', 'MAE', 'R²']
reg_summary = reg_summary.round(4)

# ── KNN 回归：最优配置逐折结果 ──
reg_fold_rows = []
for fold, (tr, val) in enumerate(kf.split(X_d), 1):
    X_tr, X_val = X_d[tr], X_d[val]
    y_tr, y_val = y_d[tr], y_d[val]
    if bsc:
        sc_ = StandardScaler(); X_tr = sc_.fit_transform(X_tr); X_val = sc_.transform(X_val)
    m = KNeighborsRegressor(n_neighbors=bk, weights=bw); m.fit(X_tr, y_tr)
    met = reg_metrics(y_val, m.predict(X_val))
    reg_fold_rows.append({'折次': f'Fold {fold}', **{k: round(v, 4) for k, v in met.items()}})
reg_fold_df = pd.DataFrame(reg_fold_rows)
# 添加均值行
reg_fold_df.loc[len(reg_fold_df)] = {
    '折次': '均值',
    'MSE':  round(reg_fold_df['MSE'].mean(), 4),
    'RMSE': round(reg_fold_df['RMSE'].mean(), 4),
    'MAE':  round(reg_fold_df['MAE'].mean(), 4),
    'R²':   round(reg_fold_df['R²'].mean(), 4),
}

# ── KNN 回归 vs 线性回归对比表 ──
reg_compare = pd.DataFrame([
    {'模型': '线性回归',
     'MSE':  round(lr_res['MSE'][0], 4),
     'RMSE': round(lr_res['RMSE'][0], 4),
     'MAE':  round(lr_res['MAE'][0], 4),
     'R²':   round(lr_res['R²'][0], 4)},
    {'模型': f"KNN最优({best_knn['label']})",
     'MSE':  round(best_knn['MSE'], 4),
     'RMSE': round(best_knn['RMSE'], 4),
     'MAE':  round(best_knn['MAE'], 4),
     'R²':   round(best_knn['R²'], 4)},
])

# ── KNN 分类：参数对比汇总表 ──
cls_summary = pd.DataFrame(cls_rows)[['label', 'Accuracy', 'Precision', 'Recall', 'F1']]
cls_summary.columns = ['参数设置', 'Accuracy', 'Precision', 'Recall', 'F1']
cls_summary = cls_summary.round(4)

# ── KNN 分类：最优配置逐折结果 ──
cls_fold_rows = []
for fold, (tr, val) in enumerate(kf.split(X_c), 1):
    X_tr, X_val = X_c[tr], X_c[val]
    y_tr, y_val = y_c[tr], y_c[val]
    if bcsc:
        sc_ = StandardScaler(); X_tr = sc_.fit_transform(X_tr); X_val = sc_.transform(X_val)
    m = KNeighborsClassifier(n_neighbors=bck, weights=bcw); m.fit(X_tr, y_tr)
    met = cls_metrics(y_val, m.predict(X_val))
    cls_fold_rows.append({'折次': f'Fold {fold}', **{k: round(v, 4) for k, v in met.items()}})
cls_fold_df = pd.DataFrame(cls_fold_rows)
cls_fold_df.loc[len(cls_fold_df)] = {
    '折次':      '均值',
    'Accuracy':  round(cls_fold_df['Accuracy'].mean(), 4),
    'Precision': round(cls_fold_df['Precision'].mean(), 4),
    'Recall':    round(cls_fold_df['Recall'].mean(), 4),
    'F1':        round(cls_fold_df['F1'].mean(), 4),
}

# ── KNN 分类 vs 逻辑回归对比表 ──
cls_compare = pd.DataFrame([
    {'模型': '逻辑回归(C=1.0,标准化)',
     'Accuracy':  round(lr_cls_res['Accuracy'][0], 4),
     'Precision': round(lr_cls_res['Precision'][0], 4),
     'Recall':    round(lr_cls_res['Recall'][0], 4),
     'F1':        round(lr_cls_res['F1'][0], 4)},
    {'模型': f"KNN最优({best_knn_cls['label']})",
     'Accuracy':  round(best_knn_cls['Accuracy'], 4),
     'Precision': round(best_knn_cls['Precision'], 4),
     'Recall':    round(best_knn_cls['Recall'], 4),
     'F1':        round(best_knn_cls['F1'], 4)},
])

# ── 写入 Excel，每个表一个 sheet ──
with pd.ExcelWriter('task3_3_results.xlsx', engine='openpyxl') as writer:
    reg_summary.to_excel(writer,  sheet_name='KNN回归_参数对比',   index=False)
    reg_fold_df.to_excel(writer,  sheet_name='KNN回归_最优5折详情', index=False)
    reg_compare.to_excel(writer,  sheet_name='KNN回归vs线性回归',   index=False)
    cls_summary.to_excel(writer,  sheet_name='KNN分类_参数对比',   index=False)
    cls_fold_df.to_excel(writer,  sheet_name='KNN分类_最优5折详情', index=False)
    cls_compare.to_excel(writer,  sheet_name='KNN分类vs逻辑回归',   index=False)

print("结果数据已保存：task3_3_results.xlsx（6个sheet）")
print("\n完成！")
