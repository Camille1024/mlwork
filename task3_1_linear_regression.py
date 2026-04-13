"""
3.1 线性回归实验 - Diabetes 数据集
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ─────────────────────────────────────────
# 1. 加载数据
# ─────────────────────────────────────────
df = pd.read_csv('data/diabetes/diabetes.csv')
X = df.drop(columns='target').values
y = df['target'].values
feature_names = df.drop(columns='target').columns.tolist()

print("=" * 60)
print("数据集概览")
print(f"  样本数: {X.shape[0]}，特征数: {X.shape[1]}")
print(f"  目标值范围: [{y.min():.1f}, {y.max():.1f}]，均值: {y.mean():.2f}")
print("=" * 60)


def evaluate(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        'MSE':  mse,
        'RMSE': np.sqrt(mse),
        'MAE':  mean_absolute_error(y_true, y_pred),
        'R²':   r2_score(y_true, y_pred),
    }


def print_metrics(metrics, label=""):
    if label:
        print(f"  [{label}]")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}")


# ─────────────────────────────────────────
# 2. 五折交叉验证（基准：不标准化，test_size=0.2）
# ─────────────────────────────────────────
print("\n【2. 五折交叉验证（不标准化）】")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {'MSE': [], 'RMSE': [], 'MAE': [], 'R²': []}
fold_details = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    model = LinearRegression()
    model.fit(X_tr, y_tr)
    m = evaluate(y_val, model.predict(X_val))
    fold_details.append(m)
    for k in cv_results:
        cv_results[k].append(m[k])
    print(f"  Fold {fold}: MSE={m['MSE']:.2f}  RMSE={m['RMSE']:.2f}  MAE={m['MAE']:.2f}  R²={m['R²']:.4f}")

print("  " + "-" * 50)
print(f"  均值:  MSE={np.mean(cv_results['MSE']):.2f}  RMSE={np.mean(cv_results['RMSE']):.2f}"
      f"  MAE={np.mean(cv_results['MAE']):.2f}  R²={np.mean(cv_results['R²']):.4f}")
print(f"  标准差: MSE={np.std(cv_results['MSE']):.2f}  RMSE={np.std(cv_results['RMSE']):.2f}"
      f"  MAE={np.std(cv_results['MAE']):.2f}  R²={np.std(cv_results['R²']):.4f}")


# ─────────────────────────────────────────
# 3. 不同划分比例 & 随机种子对比
# ─────────────────────────────────────────
print("\n【3. 不同划分比例与随机种子对比（不标准化）】")
configs = [
    (0.2, 42), (0.2, 0), (0.2, 123),
    (0.3, 42), (0.3, 0),
    (0.1, 42),
]
header = f"{'test_size':>10} {'seed':>6} {'MSE':>10} {'RMSE':>10} {'MAE':>10} {'R²':>8}"
print("  " + header)
print("  " + "-" * len(header))
for test_size, seed in configs:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)
    m = LinearRegression().fit(X_tr, y_tr)
    met = evaluate(y_te, m.predict(X_te))
    print(f"  {test_size:>10.1f} {seed:>6d} {met['MSE']:>10.2f} {met['RMSE']:>10.2f}"
          f" {met['MAE']:>10.2f} {met['R²']:>8.4f}")


# ─────────────────────────────────────────
# 4. 标准化 vs 不标准化对比（5折CV）
# ─────────────────────────────────────────
print("\n【4. 标准化 vs 不标准化（5折交叉验证均值）】")
results_compare = {}
for use_scaler, label in [(False, "不标准化"), (True, "标准化")]:
    cv_mse, cv_r2, cv_mae = [], [], []
    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        if use_scaler:
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_tr)
            X_val = sc.transform(X_val)
        model = LinearRegression().fit(X_tr, y_tr)
        pred = model.predict(X_val)
        cv_mse.append(mean_squared_error(y_val, pred))
        cv_r2.append(r2_score(y_val, pred))
        cv_mae.append(mean_absolute_error(y_val, pred))
    results_compare[label] = {
        'MSE': np.mean(cv_mse), 'RMSE': np.mean(np.sqrt(cv_mse)),
        'MAE': np.mean(cv_mae), 'R²': np.mean(cv_r2)
    }
    print(f"  {label}: MSE={np.mean(cv_mse):.2f}  RMSE={np.mean(np.sqrt(cv_mse)):.2f}"
          f"  MAE={np.mean(cv_mae):.2f}  R²={np.mean(cv_r2):.4f}")


# ─────────────────────────────────────────
# 5. 最终模型：全量训练集训练，输出系数分析
# ─────────────────────────────────────────
print("\n【5. 最终模型系数与特征重要性（全量80%训练集）】")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
final_model = LinearRegression().fit(X_train, y_train)
y_pred = final_model.predict(X_test)
final_met = evaluate(y_test, y_pred)
print_metrics(final_met, "测试集")

coef_df = pd.DataFrame({
    'feature': feature_names,
    'coefficient': final_model.coef_,
    'abs_coef': np.abs(final_model.coef_)
}).sort_values('abs_coef', ascending=False)

print(f"\n  截距: {final_model.intercept_:.4f}")
print(f"\n  {'特征':<8} {'系数':>12} {'|系数|':>10}")
print("  " + "-" * 34)
for _, row in coef_df.iterrows():
    print(f"  {row['feature']:<8} {row['coefficient']:>12.4f} {row['abs_coef']:>10.4f}")


# ─────────────────────────────────────────
# 6. 可视化
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 图1: 真实值 vs 预测值
ax = axes[0]
ax.scatter(y_test, y_pred, alpha=0.6, color='steelblue', edgecolors='white', s=40)
lim = [min(y_test.min(), y_pred.min()) - 5, max(y_test.max(), y_pred.max()) + 5]
ax.plot(lim, lim, 'r--', lw=1.5, label='Perfect fit')
ax.set_xlabel('True Value')
ax.set_ylabel('Predicted Value')
ax.set_title(f'True vs Predicted\nR²={final_met["R²"]:.4f}  RMSE={final_met["RMSE"]:.2f}')
ax.legend()

# 图2: 残差分布
ax = axes[1]
residuals = y_test - y_pred
ax.hist(residuals, bins=20, color='steelblue', edgecolor='white', alpha=0.8)
ax.axvline(0, color='red', linestyle='--', lw=1.5)
ax.set_xlabel('Residual')
ax.set_ylabel('Count')
ax.set_title(f'Residual Distribution\nmean={residuals.mean():.2f}  std={residuals.std():.2f}')

# 图3: 特征系数柱状图
ax = axes[2]
colors = ['tomato' if c > 0 else 'steelblue' for c in coef_df['coefficient']]
bars = ax.barh(coef_df['feature'], coef_df['coefficient'], color=colors)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Coefficient')
ax.set_title('Feature Coefficients')

plt.tight_layout()
plt.savefig('task3_1_results.png', dpi=150, bbox_inches='tight')
print("\n图像已保存：task3_1_results.png")

# ─────────────────────────────────────────
# 7. 真实值与预测值对比表（前20条）
# ─────────────────────────────────────────
print("\n【6. 真实值与预测值对比（前20条测试样本）】")
compare_df = pd.DataFrame({
    '真实值': y_test[:20],
    '预测值': np.round(y_pred[:20], 2),
    '误差': np.round(y_test[:20] - y_pred[:20], 2)
})
print(compare_df.to_string(index=False))

# ─────────────────────────────────────────
# 8. 保存结果到 Excel
# ─────────────────────────────────────────
# 5折CV逐折结果
fold_data = []
for fold, (train_idx, val_idx) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(X), 1):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]
    m = LinearRegression().fit(X_tr, y_tr)
    met = evaluate(y_val, m.predict(X_val))
    fold_data.append({'折次': f'Fold {fold}', **{k: round(v, 4) for k, v in met.items()}})
fold_df = pd.DataFrame(fold_data)
fold_df.loc[len(fold_df)] = {
    '折次': '均值',
    'MSE':  round(fold_df['MSE'].mean(), 4),
    'RMSE': round(fold_df['RMSE'].mean(), 4),
    'MAE':  round(fold_df['MAE'].mean(), 4),
    'R²':   round(fold_df['R²'].mean(), 4),
}

# 不同划分比例对比
split_rows = []
for test_size, seed in configs:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)
    met = evaluate(y_te, LinearRegression().fit(X_tr, y_tr).predict(X_te))
    split_rows.append({'test_size': test_size, 'random_seed': seed,
                       **{k: round(v, 4) for k, v in met.items()}})
split_df = pd.DataFrame(split_rows)

# 标准化对比
std_rows = []
kf2 = KFold(n_splits=5, shuffle=True, random_state=42)
for use_scaler, label in [(False, '不标准化'), (True, '标准化')]:
    cv_mse, cv_rmse, cv_mae, cv_r2 = [], [], [], []
    for tr, val in kf2.split(X):
        X_tr, X_val = X[tr], X[val]
        y_tr, y_val = y[tr], y[val]
        if use_scaler:
            sc = StandardScaler(); X_tr = sc.fit_transform(X_tr); X_val = sc.transform(X_val)
        pred = LinearRegression().fit(X_tr, y_tr).predict(X_val)
        mse = mean_squared_error(y_val, pred)
        cv_mse.append(mse); cv_rmse.append(np.sqrt(mse))
        cv_mae.append(mean_absolute_error(y_val, pred))
        cv_r2.append(r2_score(y_val, pred))
    std_rows.append({'是否标准化': label,
                     'MSE': round(np.mean(cv_mse), 4), 'RMSE': round(np.mean(cv_rmse), 4),
                     'MAE': round(np.mean(cv_mae), 4), 'R²':   round(np.mean(cv_r2), 4)})
std_df = pd.DataFrame(std_rows)

# 特征系数
coef_out = coef_df[['feature', 'coefficient']].copy()
coef_out.columns = ['特征', '系数']
coef_out['系数'] = coef_out['系数'].round(4)

# 真实值vs预测值（全部测试集）
pred_df = pd.DataFrame({
    '真实值': y_test,
    '预测值': np.round(y_pred, 2),
    '误差':   np.round(y_test - y_pred, 2)
})

with pd.ExcelWriter('task3_1_results.xlsx', engine='openpyxl') as writer:
    fold_df.to_excel(writer,  sheet_name='5折CV逐折结果',    index=False)
    split_df.to_excel(writer, sheet_name='划分比例对比',       index=False)
    std_df.to_excel(writer,   sheet_name='标准化对比',         index=False)
    coef_out.to_excel(writer, sheet_name='特征系数',           index=False)
    pred_df.to_excel(writer,  sheet_name='真实值vs预测值',     index=False)

print("结果数据已保存：task3_1_results.xlsx（5个sheet）")
print("\n完成！")
