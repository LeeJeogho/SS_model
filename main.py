import pandas as pd
from data_loader import load_and_filter_data
from preprocessor import preprocess_data
from trainer import train_with_kfold, analyze_model_interpretation
from analyzer import analyze_passivation_correlation

def main():
    file_path = "SNDL 소자정보.xlsx"
    
    try:
        # 1. 데이터 로드 (ALD 시트, IGO 타겟)
        df_igo = load_and_filter_data(file_path, target_material='IGO')
        if df_igo.empty: return

        # 2. 전처리 전, EDA: Passivation 시각화 분석
        # (이상치가 섞여 그림이 망가지는 것을 막기 위해 임시로 SS 10 초과 불량품 제외)
        df_viz = df_igo.copy()
        df_viz['subthreshold_swing_V/dec'] = pd.to_numeric(df_viz['subthreshold_swing_V/dec'], errors='coerce')
        df_viz = df_viz[df_viz['subthreshold_swing_V/dec'] <= 10.0]
        analyze_passivation_correlation(df_viz)
        
        # 3. 데이터 전처리 (Drop 컬럼들이 적용된 전체 X, y 획득)
        X, y, preprocessor = preprocess_data(df_igo)
        
        # 4. K-Fold 학습 및 평가 (편차 표시)
        final_model = train_with_kfold(X, y, preprocessor, n_splits=5)
        
        # 5. 모델 해석 (Permutation Importance & SHAP Plot)
        analyze_model_interpretation(final_model, X, y, preprocessor)
        
    except FileNotFoundError:
        print(f"오류: '{file_path}' 파일을 찾을 수 없습니다.")

if __name__ == "__main__":
    main()