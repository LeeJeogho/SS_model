import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.inspection import permutation_importance
import scipy.sparse

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

def train_with_kfold(X, y, preprocessor, n_splits=5):
    """
    K-Fold 교차검증을 통해 결정계수와 MAE의 평균 및 편차를 계산합니다.
    """
    print(f"\n[{n_splits}-Fold 교차검증 시작]")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    r2_scores, mae_scores = [], []
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', TransformedTargetRegressor(regressor=xgb, func=np.log1p, inverse_func=np.expm1))
        ])
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        r2_scores.append(r2_score(y_test, y_pred))
        mae_scores.append(mean_absolute_error(y_test, y_pred))
        print(f" Fold {fold+1} - R^2: {r2_scores[-1]:.4f}, MAE: {mae_scores[-1]:.4f}")
        
    print("\n" + "="*40)
    print("📊 K-Fold 교차검증 최종 결과 (평균 ± 표준편차)")
    print("="*40)
    print(f" R^2 Score : {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")
    print(f" MAE       : {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")
    print("="*40)
    
    # 해석(SHAP 등)을 위해 전체 데이터로 최종 모델 학습
    final_xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
    final_model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', TransformedTargetRegressor(regressor=final_xgb, func=np.log1p, inverse_func=np.expm1))
    ])
    final_model.fit(X, y)
    
    return final_model

def analyze_model_interpretation(model, X, y, preprocessor):
    """
    Permutation Importance와 Information Gain을 종합하여 비교하고, SHAP Plot을 생성합니다.
    """
    print("\n[1/3] Permutation Importance 계산 중...")
    perm_result = permutation_importance(model, X, y, n_repeats=10, random_state=42, scoring='neg_mean_absolute_error')
    
    print("[2/3] XGBoost Information Gain 계산 중...")
    actual_xgb = model.named_steps['regressor'].regressor_
    importances_gain = actual_xgb.feature_importances_
    
    # 전처리된 파생 변수명 추출
    num_cols = preprocessor.transformers_[0][2]
    cat_cols_orig = preprocessor.transformers_[1][2]
    cat_cols_encoded = preprocessor.transformers_[1][1].named_steps['onehot'].get_feature_names_out(cat_cols_orig)
    feature_names = num_cols + list(cat_cols_encoded)
    
    # Information Gain을 원본 컬럼 기준으로 합산 (100% 기준)
    importance_dict = {feat: imp for feat, imp in zip(feature_names, importances_gain)}
    aggregated_gain = {}
    
    for col in X.columns:
        if col in num_cols:
            aggregated_gain[col] = importance_dict.get(col, 0.0)
        elif col in cat_cols_orig:
            aggregated_gain[col] = sum(imp for feat, imp in importance_dict.items() if feat.startswith(col + '_'))
            
    # 3. 두 지표를 하나의 DataFrame으로 병합
    comparison_df = pd.DataFrame({
        'Feature': X.columns,
        'Permutation (MAE 변화량)': perm_result.importances_mean,
        'XGBoost Gain (%)': [aggregated_gain.get(col, 0.0) * 100 for col in X.columns]
    }).sort_values(by='Permutation (MAE 변화량)', ascending=False)
    
    print("\n" + "="*65)
    print("🔍 변수 중요도 종합 비교표 (Permutation vs Information Gain)")
    print("="*65)
    # 가독성을 위해 포맷팅 (Gain은 %로, Permutation은 소수점 4자리로)
    comparison_df_styled = comparison_df.copy()
    comparison_df_styled['XGBoost Gain (%)'] = comparison_df_styled['XGBoost Gain (%)'].map('{:.2f}%'.format)
    comparison_df_styled['Permutation (MAE 변화량)'] = comparison_df_styled['Permutation (MAE 변화량)'].map('{:.4f}'.format)
    print(comparison_df_styled.head(10).to_string(index=False))
    print("="*65)
    
    print("\n[3/3] SHAP Summary Plot 생성 중...")
    # SHAP 분석 시각화 로직
    X_transformed = preprocessor.transform(X)
    
    import scipy.sparse
    if scipy.sparse.issparse(X_transformed):
        X_transformed = X_transformed.toarray()
    X_transformed_df = pd.DataFrame(X_transformed, columns=feature_names)
    
    explainer = shap.TreeExplainer(actual_xgb)
    shap_values = explainer.shap_values(X_transformed_df)
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_transformed_df, show=False)
    plt.title("SHAP Summary Plot (XGBoost)", fontsize=16)
    plt.tight_layout()
    plt.show()