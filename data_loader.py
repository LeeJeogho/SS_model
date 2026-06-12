import pandas as pd

def load_and_filter_data(file_path: str, target_material: str = 'IGO') -> pd.DataFrame:
    """
    엑셀 파일에서 ALD 시트만 불러와 특정 채널 물질을 필터링합니다.
    """
    print(f"데이터 로드 중: {file_path} (ALD data 시트만)")
    
    # ALD 시트만 불러오기
    df_ald = pd.read_excel(file_path, sheet_name='ALD data')
    
    # 채널 물질 필터링
    df_filtered = df_ald[df_ald['channel_material_name'] == target_material].copy()
    
    print(f"ALD 데이터 내 '{target_material}' 필터링 완료: 총 {len(df_filtered)}개의 샘플 확보")
    
    return df_filtered