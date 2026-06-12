import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 한글 폰트 깨짐 방지 설정
plt.rcParams['font.family'] = 'Malgun Gothic' # Mac 사용 시 'AppleGothic'으로 변경
plt.rcParams['axes.unicode_minus'] = False

def analyze_passivation_correlation(df):
    """
    Passivation 물질과 두께에 따른 SS 값의 분포와 상관성을 시각화합니다.
    """
    print("\n[EDA] Passivation 물질과 두께의 상관성 분석 중...")
    
    target = 'subthreshold_swing_V/dec'
    mat_col = 'passivation_layer_material'
    thick_col = 'passivation_layer_thickness'
    
    if mat_col not in df.columns or thick_col not in df.columns:
        print("경고: Passivation 관련 컬럼을 찾을 수 없습니다.")
        return
        
    # [🌟 핵심 수정 부분] 원본 데이터를 보호하면서, 그래프용 두께 데이터의 '-'를 결측치로 안전하게 숫자 변환
    df_plot = df.copy()
    df_plot[thick_col] = df_plot[thick_col].replace('-', np.nan)
    df_plot[thick_col] = pd.to_numeric(df_plot[thick_col], errors='coerce')
    
    plt.figure(figsize=(10, 6))
    
    # X축: 두께, Y축: SS값, 색상(Hue): 물질 종류
    sns.scatterplot(data=df_plot, x=thick_col, y=target, hue=mat_col, s=150, alpha=0.8, edgecolor='k')
    
    plt.title("Passivation 물질 및 두께에 따른 SS (Subthreshold Swing) 분포", fontsize=14)
    plt.xlabel("Passivation Layer Thickness (nm)", fontsize=12)
    plt.ylabel("Subthreshold Swing (V/dec)", fontsize=12)
    plt.legend(title="Material", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # 그래프를 띄웁니다 (그래프 창을 닫아야 다음 학습 단계로 넘어갑니다)
    plt.show()