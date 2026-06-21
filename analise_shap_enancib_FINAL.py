"""
============================================================
ANÁLISE SHAP APROFUNDADA — ARTIGO ENANCIB 2026
Versão FINAL calibrada para os arquivos reais da tese
Autora: Danielle Pontes
============================================================

ARQUIVOS NECESSÁRIOS (mesmo diretório do script):
  MDL_ModeloXgboost.pkl
  MDL_Top46Features.pkl
  MDL_ThresholdOtimo.pkl
  DAD_14_DadosFeaturesTreinamento.xlsx  ← dataset com as 46 features
  DAD_20_ClassificacaoNovasContas.xlsx  ← 362k contas classificadas

NOTA: MDL_Scaler.pkl e MDL_Imputer.pkl são recriados automaticamente
a partir do DAD_14, pois os originais apresentaram incompatibilidade.

SAÍDAS:
  Fig1_SHAP_Dimensoes.png    Nível 1: peso por dimensão
  Fig2_SHAP_Dependence.png   Nível 2: limiares das top variáveis
  Fig3_SHAP_por_Area.png     Nível 3: SHAP × área do conhecimento
  tabela_dimensoes.csv
  tabela_areas.csv
============================================================
"""

import pickle, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

BASE_DIR   = Path(".")
OUTPUT_DIR = Path(".")

# ── Paleta e estilo ────────────────────────────────────────────────────────────
CORES = {
    "Atividade":    "#1D9E75",
    "Temporalidade":"#534AB7",
    "Textualidade": "#D85A30",
    "Sentimento":   "#BA7517",
    "Perfil":       "#185FA5",
    "Outra":        "#888780",
}
plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.color":"#B4B2A9",
    "grid.linewidth":0.5,"grid.alpha":0.5,"figure.dpi":180,
})

# ── Mapeamento variáveis → dimensões (nomes reais do modelo) ──────────────────
DIMENSOES = {
    "Atividade": [
        "QTDPOSTS","QTDDOIS","QTDSUBAREA","QTDGRANDEAREA",
        "taxa_posts_repetidos","media_palavras_cientificas",
    ],
    "Temporalidade": [
        "media_tempo_entre_posts","desvio_tempo_entre_posts",
        "media_hora","desvio_hora","media_dia_semana",
        "posts_dia_util","posts_fim_de_semana",
    ],
    "Textualidade": [
        "media_palavras","media_caracteres","tamanho_medio_post",
        "media_hashtags","media_links","media_mentions",
        "media_exclamacoes","media_interrogacoes","media_pontuacao_excessiva",
        "diversidade_vocabulario","media_legibilidade","taxa_maiusculas",
        "media_emojis",
    ],
    "Sentimento": [
        "media_sentimento",
    ],
    "Perfil": [
        "media_seguidores","tamanho_name","quantidade_palavras_name",
        "maioria_maiuscula_name","contém_números_name","entropia_name",
        "contém_emoji_name","tamanho_username","digitos_username",
        "letras_username","especial_username","proporcao_digitos_username",
        "tem_numeros_fim_username","contém_bot_username","entropia_username",
        "tem_repeticoes_username","similaridade_jaccard","similaridade_levenshtein",
        "username_é_abreviação",
    ],
}

def dim_de(f):
    for d, lst in DIMENSOES.items():
        if f in lst: return d
    return "Outra"


# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("ANÁLISE SHAP APROFUNDADA — ENANCIB 2026")
    print("=" * 60)

    # 1. Carregar modelo e features
    features  = list(pickle.load(open(BASE_DIR/"MDL_Top46Features.pkl","rb")))
    modelo    = pickle.load(open(BASE_DIR/"MDL_ModeloXgboost.pkl","rb"))
    threshold = float(pickle.load(open(BASE_DIR/"MDL_ThresholdOtimo.pkl","rb")))
    print(f"Modelo: XGBClassifier | {len(features)} features | threshold={threshold:.4f}")

    # 2. Carregar DAD_14 e recriar Imputer/Scaler
    print("\n▶ Carregando DAD_14 e recriando Imputer/Scaler...")
    df14 = pd.read_excel(BASE_DIR/"DAD_14_DadosFeaturesTreinamento.xlsx")
    X14  = df14[features].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="mean"); X_imp = imputer.fit_transform(X14)
    scaler  = StandardScaler();              X_sc  = scaler.fit_transform(X_imp)
    print(f"  {len(df14):,} contas de treino | {imputer.n_features_in_} features")

    # 3. Calcular SHAP sobre o conjunto de treino
    X_df = pd.DataFrame(X_sc, columns=features)
    expl = shap.TreeExplainer(modelo)
    sv   = expl.shap_values(X_df)
    print(f"  SHAP calculado: {sv.shape}")

    # ── NÍVEL 1: Peso por dimensão ─────────────────────────────────────────────
    print("\n══ NÍVEL 1 — Peso por dimensão comportamental ══")
    shap_med = pd.DataFrame({
        "feature":  features,
        "shap_med": np.abs(sv).mean(axis=0),
        "dimensao": [dim_de(f) for f in features],
    })
    dim_res = (shap_med.groupby("dimensao")["shap_med"].sum().reset_index()
               .rename(columns={"shap_med":"total"}))
    dim_res["pct"] = (dim_res["total"]/dim_res["total"].sum()*100).round(1)
    dim_res = dim_res.sort_values("pct",ascending=False).reset_index(drop=True)
    print(dim_res[["dimensao","pct"]].to_string(index=False))

    fig, ax = plt.subplots(figsize=(8,4.5))
    cores = [CORES.get(d,"#888780") for d in dim_res["dimensao"]]
    bars  = ax.barh(dim_res["dimensao"], dim_res["pct"],
                    color=cores, height=0.55, edgecolor="white", linewidth=0.5)
    for bar, pct in zip(bars, dim_res["pct"]):
        ax.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
                f"{pct:.1f}%", va="center", fontsize=10.5)
    ax.set_xlabel("Peso explicativo relativo (%)")
    ax.set_xlim(0, dim_res["pct"].max()*1.18)
    ax.set_title("Contribuição relativa de cada dimensão comportamental\n"
                 "para a classificação de bots e humanos (valores SHAP)", pad=12)
    ax.invert_yaxis(); plt.tight_layout()
    fig.savefig(OUTPUT_DIR/"Fig1_SHAP_Dimensoes.png", bbox_inches="tight"); plt.close()
    shap_med.to_csv(OUTPUT_DIR/"tabela_dimensoes.csv", index=False)
    print(f"  ✔ Fig1_SHAP_Dimensoes.png")

    # ── NÍVEL 2: Dependence plots ──────────────────────────────────────────────
    print("\n══ NÍVEL 2 — Dependence plots (limiares) ══")
    top4 = [features[i] for i in np.argsort(np.abs(sv).mean(axis=0))[::-1][:4]]
    print(f"  Top 4: {top4}")

    fig, axes = plt.subplots(2,2,figsize=(11,8))
    for ax, var in zip(axes.flatten(), top4):
        idx   = features.index(var)
        x_val = df14[var].values if var in df14.columns else X_df[var].values
        y_val = sv[:, idx]
        cor   = CORES.get(dim_de(var),"#888780")
        ax.scatter(x_val, y_val, alpha=0.2, s=6, color=cor, linewidths=0)
        ax.axhline(0, color="#B4B2A9", linewidth=1, linestyle="--", alpha=0.8)
        tmp = pd.DataFrame({"x":x_val,"y":y_val}).dropna().sort_values("x")
        if len(tmp)>20:
            w = max(10,len(tmp)//30)
            tmp["sm"] = tmp["y"].rolling(w,center=True,min_periods=1).mean()
            ax.plot(tmp["x"],tmp["sm"],color=cor,linewidth=2,alpha=0.9)
        ax.set_xlabel(var, fontsize=9.5)
        ax.set_ylabel("Valor SHAP\n(↑ bot  ↓ humano)", fontsize=8.5)
        ax.set_title(f"{var}  [{dim_de(var)}]", fontsize=9.5, pad=5)
    fig.suptitle("Dependence plots — limiares das variáveis mais explicativas\n"
                 "Cada ponto = uma conta; eixo Y = contribuição SHAP para classificação como bot",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR/"Fig2_SHAP_Dependence.png", bbox_inches="tight"); plt.close()
    print(f"  ✔ Fig2_SHAP_Dependence.png")

    # ── NÍVEL 3: SHAP × Grande área do conhecimento ───────────────────────────
    print("\n══ NÍVEL 3 — SHAP × Área do conhecimento ══")
    df20 = pd.read_excel(BASE_DIR/"DAD_20_ClassificacaoNovasContas.xlsx")
    print(f"  DAD_20: {len(df20):,} contas")

    for f in features:
        if f not in df20.columns:
            df20[f] = 0.0

    df20["_alvo"] = df20["Classificacao"].astype(int)

    resumo = (df20.groupby("QTDGRANDEAREA")
              .agg(total=("_alvo","count"), bots=("_alvo","sum")).reset_index())
    resumo["pct_bots"] = resumo["bots"]/resumo["total"]*100
    grupos = resumo[resumo["total"]>=50].sort_values("pct_bots",ascending=False)

    resultados = []
    for _, row in grupos.iterrows():
        grp = row["QTDGRANDEAREA"]; pct_b = row["pct_bots"]
        sub = df20[df20["QTDGRANDEAREA"]==grp].copy()
        X_s  = sub[features].apply(pd.to_numeric, errors="coerce")
        X_si = imputer.transform(X_s)
        X_ss = scaler.transform(X_si)
        sv2  = shap.TreeExplainer(modelo).shap_values(pd.DataFrame(X_ss,columns=features))
        sm2  = pd.DataFrame({"feature":features,"shap":np.abs(sv2).mean(axis=0),
                              "dimensao":[dim_de(f) for f in features]})
        dr   = (sm2.groupby("dimensao")["shap"].sum().reset_index()
                .rename(columns={"shap":"total"}))
        dr["pct"]      = (dr["total"]/dr["total"].sum()*100).round(1)
        dr["area"]     = f"Área {int(grp)}"
        dr["pct_bots"] = round(pct_b,1)
        dr["n_contas"] = len(sub)
        resultados.append(dr)

    df_res = pd.concat(resultados, ignore_index=True)
    df_res.to_csv(OUTPUT_DIR/"tabela_areas.csv", index=False)

    pivot = df_res.pivot_table(index="dimensao",columns="area",values="pct",aggfunc="mean")
    ordem = (df_res[["area","pct_bots"]].drop_duplicates()
             .sort_values("pct_bots",ascending=False)["area"].tolist())
    pivot = pivot[[c for c in ordem if c in pivot.columns]]
    pct_d = df_res[["area","pct_bots"]].drop_duplicates().set_index("area")["pct_bots"].to_dict()

    fig, ax = plt.subplots(figsize=(max(8,len(pivot.columns)*1.5),5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrBr",
                linewidths=0.5, linecolor="white", annot_kws={"size":9}, ax=ax,
                cbar_kws={"label":"Peso explicativo (%)","shrink":0.8})
    novos = [f"{c}\n({pct_d.get(c,0):.0f}% bots)" for c in pivot.columns]
    ax.set_xticklabels(novos, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    ax.set_xlabel("Grande área do conhecimento (% de bots)", fontsize=10, labelpad=10)
    ax.set_ylabel("Dimensão comportamental", fontsize=10)
    ax.set_title("Peso relativo (%) de cada dimensão SHAP por grande área\n"
                 "Áreas ordenadas da maior para menor presença de bots",
                 fontsize=11, pad=12)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR/"Fig3_SHAP_por_Area.png", bbox_inches="tight"); plt.close()
    print(f"  ✔ Fig3_SHAP_por_Area.png")
    print(f"  ✔ tabela_areas.csv")

    print("\n" + "="*60)
    print("✔ Análise concluída.")
    print("="*60)

if __name__ == "__main__":
    main()
