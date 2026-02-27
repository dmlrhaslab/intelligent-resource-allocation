# ======================================
# Data preparation
# ======================================
def prepare_train_test_split(csv_path: str, test_ratio: float = 0.1):
    """
    Divide o dataset em treino e teste temporal
    Últimos test_ratio% dos jobs vão para teste (jobs futuros)
    """
    print("=" * 70)
    print("📊 PREPARANDO SPLIT TEMPORAL DOS DADOS")
    print("=" * 70)
    
    # Carregar dataset completo
    df = pd.read_csv(csv_path)
    total_jobs = len(df)
    
    # Calcular ponto de divisão
    split_point = int(total_jobs * (1 - test_ratio))
    
    # Dividir temporalmente
    df_train = df.iloc[:split_point].copy()
    df_test = df.iloc[split_point:].copy()
    
    # Save datasets
    train_path = "BW_data_training_split.csv"
    test_path = "BW_data_test_split.csv"
    
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    
    print(f"Dataset original: {csv_path}")
    print(f"   Total de jobs: {total_jobs:,}")
    print()
    print(f"Split realizado:")
    print(f"   🔵 Treino: {len(df_train):,} jobs ({len(df_train)/total_jobs*100:.1f}%) → {train_path}")
    print(f"   🟢 Teste:  {len(df_test):,} jobs ({len(df_test)/total_jobs*100:.1f}%) → {test_path}")
    print()
    print(f"⏰ Jobs de teste são temporalmente POSTERIORES aos de treino")
    print(f"   Último job treino: índice {split_point-1}")
    print(f"   Primeiro job teste: índice {split_point}")
    print("=" * 70)
    print()
    
    return train_path, test_path, len(df_train), len(df_test)