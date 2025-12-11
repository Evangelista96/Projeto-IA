import streamlit as st
import pandas as pd
import numpy as np
import unicodedata
import re
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="Monitoramento IDEB - Paraná",
    page_icon="",
    layout="wide"
)

# --- FUNÇÕES UTILITÁRIAS (ETL) ---
def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = str(text).replace('\n', ' ')
    text = unicodedata.normalize('NFKD', text).encode('ASCII', 'ignore').decode('utf-8')
    text = text.lower()
    text = re.sub(r'[^a-z0-9 _]', '', text)
    return text.strip()

@st.cache_data
def load_data(file_pr, file_goals):
    """
    Carrega, limpa e cruza os dados. Cache para performance.
    """
    # 1. Carregar Dados PR
    try:
        df_pr = pd.read_csv(file_pr)
    except:
        df_pr = pd.read_csv(file_pr, encoding='latin1')

    # 2. Carregar Metas Antigas
    try:
        df_goals = pd.read_csv(file_goals, encoding='latin1')
    except:
        df_goals = pd.DataFrame()

    # 3. Limpeza DF Principal
    df_clean = df_pr.copy()
    cols_map = {
        'nome_do_municpio': 'nome_municipio',
        'ideb_2017_n_x_p': 'ideb_2017',
        'ideb_2019_n_x_p': 'ideb_2019',
        'ideb_20211_n_x_p': 'ideb_2021',
        'ideb_2023_n_x_p': 'ideb_2023',
        'metas_do_1_ciclo_do_ideb23': 'meta_2023'
    }
    rename_dict = {k: v for k, v in cols_map.items() if k in df_clean.columns}
    df_clean = df_clean.rename(columns=rename_dict)

    # Conversão Numérica
    cols_num = ['ideb_2017', 'ideb_2019', 'ideb_2021', 'ideb_2023', 'meta_2023']
    for col in cols_num:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    df_clean['join_key'] = df_clean['nome_municipio'].apply(normalize_text)

    # Merge com Metas Antigas
    if not df_goals.empty:
        col_nome = df_goals.select_dtypes(include=['object']).columns[0]
        df_goals = df_goals.rename(columns={
            col_nome: 'nome_municipio_meta',
            'metas_do_1_ciclo_do_ideb2019': 'meta_2019',
            'metas_do_1_ciclo_do_ideb2021': 'meta_2021'
        })
        df_goals['join_key'] = df_goals['nome_municipio_meta'].apply(normalize_text)
        
        # Converte metas antigas para numérico
        df_goals['meta_2019'] = pd.to_numeric(df_goals['meta_2019'], errors='coerce')
        df_goals['meta_2021'] = pd.to_numeric(df_goals['meta_2021'], errors='coerce')

        df_final = pd.merge(df_clean, df_goals[['join_key', 'meta_2019', 'meta_2021']], on='join_key', how='left')
    else:
        df_final = df_clean.copy()

    # Filtro Rede Pública
    if 'rede' in df_final.columns:
        df_final = df_final[df_final['rede'].astype(str).str.contains('Pública', case=False, na=False)].copy()

    return df_final

@st.cache_data
def run_predictions(df):
    """
    Executa Regressão Linear para todos os municípios.
    """
    df = df.copy()
    pred_notas = []
    pred_metas = []
    years_future = np.array([[2025]])

    for idx, row in df.iterrows():
        # --- Nota ---
        x_train = []
        y_train = []
        for ano in [2017, 2019, 2021, 2023]:
            col = f'ideb_{ano}'
            if col in df.columns and pd.notna(row[col]):
                x_train.append(ano)
                y_train.append(row[col])
        
        res_nota = np.nan
        if len(x_train) >= 2:
            model = LinearRegression().fit(np.array(x_train).reshape(-1, 1), y_train)
            res_nota = model.predict(years_future)[0]
        
        # --- Meta ---
        xm_train = []
        ym_train = []
        for ano in [2019, 2021, 2023]:
            col = f'meta_{ano}'
            if col in df.columns and pd.notna(row[col]):
                xm_train.append(ano)
                ym_train.append(row[col])
        
        res_meta = np.nan
        if len(xm_train) >= 2:
            model_m = LinearRegression().fit(np.array(xm_train).reshape(-1, 1), ym_train)
            res_meta = model_m.predict(years_future)[0]
        elif len(ym_train) > 0:
            res_meta = ym_train[-1] # Fallback
            
        pred_notas.append(res_nota)
        pred_metas.append(res_meta)

    df['pred_ideb_2025'] = pred_notas
    df['pred_meta_2025'] = pred_metas
    
    # Validação
    df['vai_atingir_2025'] = False
    mask = df['pred_ideb_2025'].notna() & df['pred_meta_2025'].notna()
    df.loc[mask, 'vai_atingir_2025'] = df.loc[mask, 'pred_ideb_2025'] >= df.loc[mask, 'pred_meta_2025']
    
    return df

# --- INTERFACE VISUAL ---
st.title("Painel de Análise e Previsão do IDEB (PR)")
st.markdown("Este dashboard analisa o histórico do IDEB, compara com as metas estipuladas e utiliza **Machine Learning** para projetar o desempenho em 2025.")

# --- SIDEBAR (Uploads) ---
st.sidebar.header(" Carregar Dados")
uploaded_pr = st.sidebar.file_uploader("Arquivo IDEB (Limpo/Geral)", type=['csv'])
uploaded_goals = st.sidebar.file_uploader("Arquivo Metas (2019-2021)", type=['csv'])

# Arquivos padrão (caso o usuário não faça upload)
DEFAULT_PR = 'df_pr_analise_limpo.csv'
DEFAULT_GOALS = 'Dataset IDEB_2019_2021.csv'

# Lógica de Carregamento
data_source_pr = uploaded_pr if uploaded_pr else DEFAULT_PR
data_source_goals = uploaded_goals if uploaded_goals else DEFAULT_GOALS

try:
    with st.spinner('Processando dados e gerando previsões...'):
        # 1. Carregar
        df_raw = load_data(data_source_pr, data_source_goals)
        
        # 2. Prever
        df_final = run_predictions(df_raw)
        
        st.sidebar.success("Dados processados com sucesso!")
except Exception as e:
    st.error(f"Erro ao carregar dados. Verifique se os arquivos estão na pasta ou faça o upload. Detalhe: {e}")
    st.stop()

# --- ABA 1: VISÃO GERAL (KPIs) ---
tab1, tab2, tab3 = st.tabs([" Visão Geral (Estado)", " Detalhe por Município", " Dados Completos"])

with tab1:
    st.subheader("Desempenho da Rede Pública do Paraná")
    
    # Calcular Atingimento Histórico
    kpis = {}
    for ano in [2019, 2021, 2023]:
        if f'ideb_{ano}' in df_final.columns and f'meta_{ano}' in df_final.columns:
            # Filtra onde meta não é nula
            validos = df_final[df_final[f'meta_{ano}'].notna()]
            atingiu = (validos[f'ideb_{ano}'] >= validos[f'meta_{ano}']).mean()
            kpis[ano] = atingiu

    # Calcular Projeção 2025
    validos_25 = df_final[df_final['pred_ideb_2025'].notna() & df_final['pred_meta_2025'].notna()]
    proj_2025 = validos_25['vai_atingir_2025'].mean() if len(validos_25) > 0 else 0

    # Exibir Métricas
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Meta Atingida (2019)", f"{kpis.get(2019, 0):.1%}")
    col2.metric("Meta Atingida (2021)", f"{kpis.get(2021, 0):.1%}")
    col3.metric("Meta Atingida (2023)", f"{kpis.get(2023, 0):.1%}")
    col4.metric("PROJEÇÃO 2025", f"{proj_2025:.1%}", delta="Machine Learning", delta_color="normal")

    st.markdown("---")
    
    # Gráfico de Tendência Média
    cols_score = [c for c in ['ideb_2017', 'ideb_2019', 'ideb_2021', 'ideb_2023'] if c in df_final.columns]
    cols_meta = [c for c in ['meta_2019', 'meta_2021', 'meta_2023'] if c in df_final.columns]
    
    avg_score = df_final[cols_score].mean()
    avg_meta = df_final[cols_meta].mean()
    avg_pred_s = df_final['pred_ideb_2025'].mean()
    avg_pred_m = df_final['pred_meta_2025'].mean()

    fig = go.Figure()
    
    # Histórico Nota
    years_s = [int(c.split('_')[1]) for c in cols_score]
    fig.add_trace(go.Scatter(x=years_s, y=avg_score, mode='lines+markers', name='Média IDEB (Real)', line=dict(color='blue', width=3)))
    
    # Histórico Meta
    if not avg_meta.empty:
        years_m = [int(c.split('_')[1]) for c in cols_meta]
        fig.add_trace(go.Scatter(x=years_m, y=avg_meta, mode='lines+markers', name='Média Meta (Real)', line=dict(color='green', width=3)))

    # Projeção
    if pd.notna(avg_pred_s):
        fig.add_trace(go.Scatter(x=[2023, 2025], y=[avg_score.iloc[-1], avg_pred_s], mode='lines+markers', name='Projeção Nota 2025', line=dict(color='blue', dash='dot')))
    if pd.notna(avg_pred_m):
         # Pega ultimo valor de meta valido (2023 ou anterior)
        last_val_m = avg_meta.iloc[-1] if not avg_meta.empty else avg_pred_m
        last_year_m = 2023
        fig.add_trace(go.Scatter(x=[last_year_m, 2025], y=[last_val_m, avg_pred_m], mode='lines+markers', name='Projeção Meta 2025', line=dict(color='green', dash='dot')))

    fig.update_layout(title="Evolução Média Estadual e Tendência Futura", xaxis_title="Ano", yaxis_title="Nota", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)


# --- ABA 2: DETALHE POR MUNICÍPIO ---
with tab2:
    st.subheader("Análise Individual")
    
    mun_list = sorted(df_final['nome_municipio'].unique())
    selected_mun = st.selectbox("Selecione o Município:", mun_list)
    
    if selected_mun:
        row = df_final[df_final['nome_municipio'] == selected_mun].iloc[0]
        
        # Dados do Município
        y_score_mun = []
        x_score_mun = []
        for ano in [2017, 2019, 2021, 2023]:
            if f'ideb_{ano}' in df_final.columns:
                val = row[f'ideb_{ano}']
                if pd.notna(val):
                    x_score_mun.append(ano)
                    y_score_mun.append(val)
        
        y_meta_mun = []
        x_meta_mun = []
        for ano in [2019, 2021, 2023]:
            if f'meta_{ano}' in df_final.columns:
                val = row[f'meta_{ano}']
                if pd.notna(val):
                    x_meta_mun.append(ano)
                    y_meta_mun.append(val)
        
        # Gráfico Individual
        fig_mun = go.Figure()
        fig_mun.add_trace(go.Bar(x=x_score_mun, y=y_score_mun, name='Nota IDEB', marker_color='#3498db'))
        fig_mun.add_trace(go.Scatter(x=x_meta_mun, y=y_meta_mun, mode='lines+markers', name='Meta', line=dict(color='#e74c3c', width=3)))
        
        # Adicionar Previsão 2025
        if pd.notna(row['pred_ideb_2025']):
            fig_mun.add_trace(go.Scatter(x=[2025], y=[row['pred_ideb_2025']], mode='markers', name='Previsão Nota 2025', marker=dict(size=12, symbol='star', color='#2ecc71')))
            
        if pd.notna(row['pred_meta_2025']):
            fig_mun.add_trace(go.Scatter(x=[2025], y=[row['pred_meta_2025']], mode='markers', name='Previsão Meta 2025', marker=dict(size=10, symbol='diamond', color='#e74c3c')))

        fig_mun.update_layout(title=f"Histórico e Previsão: {selected_mun}", yaxis_title="Nota", template="plotly_white")
        
        # Display
        col_graph, col_info = st.columns([2, 1])
        
        with col_graph:
            st.plotly_chart(fig_mun, use_container_width=True)
            
        with col_info:
            st.markdown(f"### Previsão 2025")
            nota_25 = row['pred_ideb_2025']
            meta_25 = row['pred_meta_2025']
            
            if pd.isna(nota_25):
                st.warning("Dados insuficientes para previsão.")
            else:
                st.metric("Nota Projetada", f"{nota_25:.2f}")
                st.metric("Meta Projetada", f"{meta_25:.2f}")
                
                if nota_25 >= meta_25:
                    st.success("Tendência: Atingirá a Meta")
                else:
                    st.error(" Tendência: Não atingirá a Meta")

# --- ABA 3: DADOS BRUTOS ---
with tab3:
    st.subheader("Base de Dados Completa")
    st.dataframe(df_final)
    
    csv = df_final.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Baixar Dados em CSV",
        data=csv,
        file_name="ideb_previsoes_2025.csv",
        mime="text/csv",
    )