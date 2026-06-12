import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def preprocess_data(df: pd.DataFrame):
    target_col = 'subthreshold_swing_V/dec'
    
    # 1. 엑셀의 '-' 기호를 실제 결측치(NaN)로 변환
    df = df.replace('-', np.nan)
    
    # 2. 타겟 변수(SS) 강제 숫자형 변환 (숫자 변환 불가 시 결측치 처리)
    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
    df = df.dropna(subset=[target_col]).copy()
    
    # --- [🌟 핵심 추가 부분] 공정 실패(Breakdown)로 간주되는 비정상적 SS 데이터 제거 ---
    # SS가 10 V/dec 이상인 것은 트랜지스터로 정상 동작하지 않는 불량품이므로 배제합니다.
    # (필요에 따라 이 threshold 값을 5.0 등으로 더 엄격하게 조절하셔도 됩니다)
    threshold = 10.0
    df = df[df[target_col] <= threshold].copy()
    print(f"이상치(SS > {threshold}) 제거 후 남은 정상 샘플 수: {len(df)}개")
    # -----------------------------------------------------------------------

    # 온도 칼럼들에 섞여 있는 '°C' 기호나 공백을 모두 지우고 순수 숫자로 변환 준비
    temp_columns = ['passivation_Annealing temperature', 'CH_annealing_temperature_°C'] # 온도 관련 칼럼명

    for col in temp_columns:
        if col in df.columns:
            # 데이터를 문자로 바꾼 뒤 '°C'와 '℃' 기호를 빈칸으로 대체하여 삭제
            df[col] = df[col].astype(str).str.replace('°C', '', regex=False).str.replace('℃', '', regex=False)

    # 데이터프레임 내의 모든 문자열(object) 칼럼을 찾아서 공백을 잘라냅니다.
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.replace(' ', '', regex=False).str.strip()

    # 3. 데이터 누수 방지를 위한 식별자, 결과 지표 및 ALD 불필요 변수 제거
    drop_cols = [
        'Name', 'Number', 'channel_material_name', 
        'field_effect_mobility_cm²/V⋅s', 'threshold_voltage_V', 'on_off_ratio',
        'CH_power_W', 'target', 'channel_width_um', 'channel_length_um' # ALD 모델링 시 노이즈 유발 변수
    ]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 4. 안전한 숫자 변환
    for col in X.columns:
        try:
            X[col] = pd.to_numeric(X[col])
        except (ValueError, TypeError):
            pass 
    
    # 5. 변수 타입 구분 및 혼합 타입 방지를 위한 범주형 강제 문자열 변환
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    X[categorical_features] = X[categorical_features].astype(str)

    # 6. 수치형/범주형 전처리 파이프라인 구축
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    return X, y, preprocessor