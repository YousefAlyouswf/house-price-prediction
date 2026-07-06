# -*- coding: utf-8 -*-
"""
==============================================================
  House Price Prediction — Ames Housing Dataset
  التنبؤ بأسعار العقارات باستخدام Machine Learning
==============================================================
Author: Yousef Al Youswf
Project: End-to-end regression model to predict residential property prices.

هذا السكربت يبني المشروع كاملاً بالترتيب:
  1. تحميل واستكشاف البيانات (EDA)
  2. تنظيف البيانات ومعالجة القيم الناقصة
  3. هندسة الخصائص (Feature Engineering)
  4. تدريب نماذج متعددة ومقارنتها
  5. تحليل النتائج وأهم العوامل المؤثرة

ملاحظة: صُمّم ليعمل كسكربت أو تُنسخ خلاياه إلى Jupyter/Colab.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')

# ==============================================================
# المرحلة 1: تحميل البيانات واستكشافها
# ==============================================================
print("=" * 60)
print("المرحلة 1: تحميل البيانات")
print("=" * 60)

train = pd.read_csv('data/train.csv')
print(f"حجم بيانات التدريب: {train.shape[0]} عقار، {train.shape[1]} عمود")

# --- إحصائيات المتغير الهدف (السعر) ---
print("\nإحصائيات السعر (SalePrice):")
print(train['SalePrice'].describe())

# ملاحظة مهمة: السعر غالباً "ملتوٍ" (skewed) — قيم عالية قليلة تسحب المتوسط.
# نتحقق من الالتواء:
print(f"\nالالتواء (Skewness) للسعر: {train['SalePrice'].skew():.2f}")
# قيمة موجبة عالية = التواء لليمين = نحتاج تحويل لوغاريتمي لاحقاً


# ==============================================================
# المرحلة 2: تنظيف البيانات ومعالجة القيم الناقصة
# ==============================================================
print("\n" + "=" * 60)
print("المرحلة 2: تنظيف البيانات")
print("=" * 60)

# نفصل الهدف عن الخصائص، ونحفظ Id جانباً
train_ID = train['Id']
y = train['SalePrice']
df = train.drop(['Id', 'SalePrice'], axis=1)

# --- نقطة ذكية: كثير من "القيم الناقصة" تعني "غير موجود" لا "مفقود" ---
# مثال: PoolQC فارغة = لا يوجد مسبح (حسب data_description.txt)
# هذه الأعمدة النصية نملؤها بـ "None" (فئة حقيقية)
none_cols = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
             'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
             'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
             'BsmtFinType2', 'MasVnrType']
for col in none_cols:
    if col in df.columns:
        df[col] = df[col].fillna('None')

# الأعمدة الرقمية المرتبطة بغياب الميزة → نملؤها بصفر
zero_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars', 'MasVnrArea',
             'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
             'BsmtFullBath', 'BsmtHalfBath']
for col in zero_cols:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# LotFrontage (واجهة الأرض): نملؤها بوسيط الحي (منطق عقاري: العقارات المتجاورة متشابهة)
df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median()))

# ما تبقّى من قيم ناقصة: رقمية بالوسيط، نصية بالأكثر تكراراً
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

print(f"القيم الناقصة المتبقية بعد التنظيف: {df.isnull().sum().sum()}")


# ==============================================================
# المرحلة 3: هندسة الخصائص (Feature Engineering)
# ==============================================================
print("\n" + "=" * 60)
print("المرحلة 3: هندسة الخصائص")
print("=" * 60)

# ننشئ خصائص جديدة ذات معنى عقاري (هنا تظهر خبرتك!)

# 1) إجمالي المساحة (القبو + الطابق الأول + الثاني) — أهم عامل عادة
df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']

# 2) إجمالي الحمامات (كامل + نصف، فوق وتحت الأرض)
df['TotalBath'] = (df['FullBath'] + 0.5 * df['HalfBath'] +
                   df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath'])

# 3) عمر العقار وقت البيع
df['HouseAge'] = df['YrSold'] - df['YearBuilt']

# 4) هل تم تجديده؟
df['IsRemodeled'] = (df['YearRemodAdd'] != df['YearBuilt']).astype(int)

# 5) إجمالي مساحة الشرفات
df['TotalPorchSF'] = (df['OpenPorchSF'] + df['EnclosedPorch'] +
                      df['3SsnPorch'] + df['ScreenPorch'] + df['WoodDeckSF'])

print("تمت إضافة 5 خصائص جديدة: TotalSF, TotalBath, HouseAge, IsRemodeled, TotalPorchSF")

# --- تحويل المتغيرات النصية لأرقام عبر One-Hot Encoding ---
df_encoded = pd.get_dummies(df, drop_first=True)
print(f"عدد الخصائص بعد الترميز: {df_encoded.shape[1]}")

# --- التحويل اللوغاريتمي للسعر (لمعالجة الالتواء) ---
# نتنبأ بـ log(price) بدل price — يحسّن الدقة كثيراً
y_log = np.log1p(y)


# ==============================================================
# المرحلة 4: تدريب النماذج ومقارنتها
# ==============================================================
print("\n" + "=" * 60)
print("المرحلة 4: تدريب النماذج")
print("=" * 60)

X = df_encoded
X_train, X_test, y_train, y_test = train_test_split(
    X, y_log, test_size=0.2, random_state=42)

print(f"بيانات التدريب: {X_train.shape[0]} | بيانات الاختبار: {X_test.shape[0]}\n")


def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    """تدريب نموذج وطباعة أدائه (بإرجاع الأسعار للمقياس الأصلي)."""
    model.fit(X_tr, y_tr)
    pred_log = model.predict(X_te)
    # نعكس اللوغاريتم لنحصل على السعر الحقيقي بالدولار
    pred = np.expm1(pred_log)
    actual = np.expm1(y_te)
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    r2 = r2_score(actual, pred)
    print(f"{name}")
    print(f"   MAE  (متوسط الخطأ):  ${mae:,.0f}")
    print(f"   RMSE (جذر الخطأ):    ${rmse:,.0f}")
    print(f"   R²   (جودة التفسير): {r2:.4f}")
    print()
    return {'name': name, 'model': model, 'mae': mae, 'rmse': rmse, 'r2': r2, 'pred': pred, 'actual': actual}


results = []

# النموذج 1: Linear Regression (الأساس المرجعي)
results.append(evaluate("1) Linear Regression",
                        LinearRegression(), X_train, y_train, X_test, y_test))

# النموذج 2: Ridge (انحدار خطي منظّم — يقاوم فرط التخصيص)
results.append(evaluate("2) Ridge Regression",
                        Ridge(alpha=10), X_train, y_train, X_test, y_test))

# النموذج 3: Random Forest (يلتقط العلاقات غير الخطية)
results.append(evaluate("3) Random Forest",
                        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
                        X_train, y_train, X_test, y_test))

# النموذج 4: Gradient Boosting (عادة الأقوى)
results.append(evaluate("4) Gradient Boosting",
                        GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                  max_depth=4, random_state=42),
                        X_train, y_train, X_test, y_test))

# --- اختيار أفضل نموذج (الأعلى R²) ---
best = max(results, key=lambda r: r['r2'])
print("=" * 60)
print(f"أفضل نموذج: {best['name']}  (R² = {best['r2']:.4f}, MAE = ${best['mae']:,.0f})")
print("=" * 60)


# ==============================================================
# المرحلة 5: تحليل النتائج والرسوم
# ==============================================================
print("\nالمرحلة 5: توليد الرسوم البيانية...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# رسم 1: توزيع السعر
axes[0, 0].hist(y, bins=50, color='steelblue', edgecolor='white')
axes[0, 0].set_title('Distribution of Sale Prices', fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Price ($)')
axes[0, 0].set_ylabel('Count')

# رسم 2: مقارنة النماذج (R²)
names = [r['name'].split(')')[1].strip() for r in results]
r2_scores = [r['r2'] for r in results]
bars = axes[0, 1].barh(names, r2_scores, color='seagreen')
axes[0, 1].set_title('Model Comparison (R²)', fontsize=13, fontweight='bold')
axes[0, 1].set_xlabel('R² Score')
axes[0, 1].set_xlim(0.8, 1.0)
for bar, score in zip(bars, r2_scores):
    axes[0, 1].text(bar.get_width() - 0.01, bar.get_y() + bar.get_height()/2,
                    f'{score:.3f}', va='center', ha='right', color='white', fontweight='bold')

# رسم 3: التنبؤ مقابل الحقيقة (لأفضل نموذج)
axes[1, 0].scatter(best['actual'], best['pred'], alpha=0.5, color='coral')
lims = [best['actual'].min(), best['actual'].max()]
axes[1, 0].plot(lims, lims, 'k--', lw=2)
axes[1, 0].set_title(f"Predicted vs Actual — {best['name'].split(')')[1].strip()}",
                     fontsize=13, fontweight='bold')
axes[1, 0].set_xlabel('Actual Price ($)')
axes[1, 0].set_ylabel('Predicted Price ($)')

# رسم 4: أهم 12 خاصية مؤثرة (من نموذج قائم على الأشجار)
tree_model = next((r['model'] for r in results if 'Forest' in r['name']), None)
if tree_model is not None:
    importances = pd.Series(tree_model.feature_importances_, index=X.columns)
    top = importances.sort_values(ascending=False).head(12)
    axes[1, 1].barh(top.index[::-1], top.values[::-1], color='mediumpurple')
    axes[1, 1].set_title('Top 12 Most Important Features', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Importance')

plt.tight_layout()
plt.savefig('results.png', dpi=120, bbox_inches='tight')
print("تم حفظ الرسوم في results.png")

# --- طباعة أهم العوامل (للـ README والمقابلة) ---
if tree_model is not None:
    print("\n=== أهم 10 عوامل تؤثر في السعر ===")
    for i, (feat, imp) in enumerate(importances.sort_values(ascending=False).head(10).items(), 1):
        print(f"  {i:2}. {feat:20} {imp:.4f}")

print("\n✓ اكتمل المشروع بنجاح.")
