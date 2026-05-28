import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns

# ── Neon Design Tokens ────────────────────────────────────────────────────────
BG      = "#050D1A"
SURF    = "#0A1628"
SURF2   = "#0D1E35"
CARD    = "#111E33"
CYAN    = "#00F5FF"
CYAN2   = "#00C9D4"
PINK    = "#FF2D78"
GREEN   = "#00FF88"
YELLOW  = "#FFD700"
PURPLE  = "#B44FFF"
ORANGE  = "#FF6B35"
TEXT    = "#E2F4FF"
SUB     = "#5A8FAA"
BORDER  = "#0D3050"
GRID    = "#0D2040"

PAL = [CYAN, PINK, GREEN, YELLOW, PURPLE, ORANGE,
       "#22D3EE","#F472B6","#4ADE80","#FBBF24"]

def _fig(w=9, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(SURF)
    return fig, ax

def _ax(ax, xlabel="", ylabel="", title=""):
    ax.set_facecolor(SURF)
    ax.tick_params(colors=TEXT, labelsize=8.5)
    ax.xaxis.label.set_color(SUB); ax.yaxis.label.set_color(SUB)
    for spine in ax.spines.values(): spine.set_edgecolor(BORDER)
    ax.grid(color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    if xlabel: ax.set_xlabel(xlabel, color=SUB, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color=SUB, fontsize=9)
    if title:  ax.set_title(title, color=TEXT, fontsize=11,
                            fontweight="bold", pad=12, loc="left")

def _fmt(ax, axis="y"):
    f = mticker.FuncFormatter(lambda x,_:
        f"{x/1e6:.1f}M" if x>=1e6 else f"{x/1e3:.0f}K" if x>=1e3 else f"{int(x)}")
    if axis=="y": ax.yaxis.set_major_formatter(f)
    else:         ax.xaxis.set_major_formatter(f)

def _tight(fig): fig.tight_layout(pad=2); return fig

def _empty(msg="No data for current filters"):
    fig, ax = plt.subplots(figsize=(7,3))
    fig.patch.set_facecolor(BG); ax.set_facecolor(SURF)
    ax.text(0.5,0.5, msg, ha="center", va="center",
            color=SUB, fontsize=10, transform=ax.transAxes, style="italic")
    ax.axis("off"); return fig

# ── 1. PIE CHART ──────────────────────────────────────────────────────────────
def pie_chart(df):
    data = df.groupby("region_label")["c_newinc"].sum().dropna()
    data = data[data>0]
    if data.empty: return _empty()
    fig, ax = plt.subplots(figsize=(7,5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    wedges, _, autos = ax.pie(
        data.values, labels=None, autopct="%1.1f%%",
        colors=PAL[:len(data)], startangle=140,
        explode=[0.04]*len(data),
        wedgeprops={"edgecolor":BG,"linewidth":2.5},
        pctdistance=0.78)
    for at in autos: at.set_color(BG); at.set_fontweight("bold"); at.set_fontsize(8)
    ax.legend(wedges, [f"{l}  ({data[l]/data.sum()*100:.1f}%)" for l in data.index],
              loc="center left", bbox_to_anchor=(0.95,0.5),
              facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.5)
    ax.set_title("TB Cases Share by WHO Region", color=TEXT,
                 fontsize=11, fontweight="bold", pad=10, loc="left")
    return _tight(fig)

# ── 2. HISTOGRAM ──────────────────────────────────────────────────────────────
def histogram(df):
    data = df["c_newinc"].dropna()
    if data.empty: return _empty()
    fig, ax = _fig(8,4.5)
    n, bins, patches = ax.hist(data, bins=50, color=CYAN, edgecolor=BG, alpha=0.85, log=True)
    for i,p in enumerate(patches): p.set_facecolor(PAL[i%len(PAL)]); p.set_alpha(0.82)
    ax.axvline(data.median(), color=PINK, lw=1.8, ls="--", label=f"Median: {data.median():,.0f}")
    ax.axvline(data.mean(),   color=GREEN, lw=1.8, ls="--", label=f"Mean: {data.mean():,.0f}")
    ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    _ax(ax, "New TB Cases (c_newinc)", "Frequency (log scale)", "Frequency Distribution of New TB Cases")
    return _tight(fig)

# ── 3. LINE CHART ─────────────────────────────────────────────────────────────
def line_chart(df):
    data = df.groupby("year")["c_newinc"].sum().reset_index().dropna()
    if data.empty: return _empty()
    fig, ax = _fig(10,4.5)
    ax.plot(data["year"], data["c_newinc"], color=CYAN, lw=2.8, zorder=3,
            marker="o", ms=3.5, markerfacecolor=TEXT, markeredgewidth=0)
    ax.fill_between(data["year"], data["c_newinc"], alpha=0.15, color=CYAN)
    _ax(ax, "Year", "Total New Cases", "Global TB Notifications Trend  (1980–2024)")
    _fmt(ax); ax.set_xlim(data["year"].min(), data["year"].max())
    return _tight(fig)

# ── 4. BAR CHART ──────────────────────────────────────────────────────────────
def bar_chart(df):
    data = df.groupby("country")["c_newinc"].sum().nlargest(15).reset_index()
    if data.empty: return _empty()
    fig, ax = _fig(9,5.5)
    bars = ax.barh(data["country"], data["c_newinc"],
                   color=[PAL[i%len(PAL)] for i in range(len(data))],
                   edgecolor=BG, linewidth=0.5)
    ax.invert_yaxis()
    for bar in bars:
        w = bar.get_width()
        ax.text(w*1.01, bar.get_y()+bar.get_height()/2,
                f"{w/1e6:.1f}M" if w>=1e6 else f"{w/1e3:.0f}K",
                va="center", color=TEXT, fontsize=7.5)
    _ax(ax, "Total New TB Cases", "", "Top 15 Countries by Cumulative TB Burden")
    _fmt(ax, "x"); ax.tick_params(axis="y", labelsize=8.5)
    return _tight(fig)

# ── 5. SCATTER PLOT ───────────────────────────────────────────────────────────
def scatter_plot(df):
    data = df[["new_sp","new_sn","region_label"]].dropna()
    if data.empty: return _empty()
    fig, ax = _fig(8,5)
    for i, reg in enumerate(data["region_label"].unique()):
        sub = data[data["region_label"]==reg]
        ax.scatter(sub["new_sp"], sub["new_sn"],
                   color=PAL[i%len(PAL)], alpha=0.55, s=22,
                   label=reg, edgecolors="none")
    _ax(ax, "Smear-Positive (new_sp)", "Smear-Negative (new_sn)",
        "Smear-Positive vs Smear-Negative TB Cases")
    _fmt(ax,"x"); _fmt(ax,"y")
    ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8, markerscale=1.8)
    return _tight(fig)

# ── 6. BOX PLOT ───────────────────────────────────────────────────────────────
def box_plot(df):
    data = df[["region_label","c_newinc"]].dropna()
    if data.empty: return _empty()
    regions = sorted(data["region_label"].unique())
    pdata = [np.log1p(data[data["region_label"]==r]["c_newinc"].values) for r in regions]
    fig, ax = _fig(9,5)
    bp = ax.boxplot(pdata, patch_artist=True, notch=False,
                    medianprops={"color":TEXT,"linewidth":2.5},
                    flierprops={"markerfacecolor":CYAN,"markersize":3,"markeredgewidth":0,"alpha":0.4},
                    whiskerprops={"color":SUB,"linewidth":1},
                    capprops={"color":SUB,"linewidth":1.5})
    for patch, color in zip(bp["boxes"], PAL):
        patch.set_facecolor(color); patch.set_alpha(0.7); patch.set_edgecolor(BG)
    ax.set_xticks(range(1,len(regions)+1))
    ax.set_xticklabels(regions, rotation=20, ha="right", color=TEXT, fontsize=8.5)
    _ax(ax, "", "log(1 + New Cases)", "TB Case Distribution by WHO Region (log scale)")
    return _tight(fig)

# ── 7. HEATMAP ────────────────────────────────────────────────────────────────
def heatmap(df):
    cols = ["c_newinc","new_sp","new_sn","new_ep","conf_rrmdr",
            "newrel_hivpos","ret_rel","new_labconf"]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    if corr.empty or corr.shape[0]<2: return _empty()
    fig, ax = plt.subplots(figsize=(8,6))
    fig.patch.set_facecolor(BG); ax.set_facecolor(SURF)
    sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=1, linecolor=BG,
                annot_kws={"size":8,"color":TEXT},
                cbar_kws={"shrink":0.75}, vmin=-1, vmax=1)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", color=TEXT)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, color=TEXT)
    ax.set_title("Feature Correlation Matrix", color=TEXT, fontsize=11,
                 fontweight="bold", pad=12, loc="left")
    ax.collections[0].colorbar.ax.tick_params(colors=TEXT)
    return _tight(fig)

# ── 8. AREA CHART ─────────────────────────────────────────────────────────────
def area_chart(df):
    data = df.groupby(["year","region_label"])["c_newinc"].sum().reset_index().dropna()
    if data.empty: return _empty()
    pivot = data.pivot(index="year", columns="region_label", values="c_newinc").fillna(0).sort_index()
    fig, ax = _fig(10,5)
    pivot.plot(kind="area", stacked=True, ax=ax,
               color=PAL[:len(pivot.columns)], alpha=0.75, linewidth=0)
    _ax(ax, "Year", "New TB Cases", "Cumulative TB Burden by WHO Region Over Time")
    _fmt(ax); ax.set_xlim(pivot.index.min(), pivot.index.max())
    ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8, loc="upper left")
    return _tight(fig)

# ── 9. COUNT PLOT ─────────────────────────────────────────────────────────────
def count_plot(df):
    data = df.dropna(subset=["c_newinc"])
    if data.empty: return _empty()
    counts = data["region_label"].value_counts().reset_index()
    counts.columns = ["region","count"]
    fig, ax = _fig(8,4.5)
    bars = ax.bar(counts["region"], counts["count"],
                  color=[PAL[i%len(PAL)] for i in range(len(counts))],
                  edgecolor=BG, linewidth=0.5)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+h*0.015,
                f"{h:,}", ha="center", va="bottom", color=TEXT, fontsize=8)
    _ax(ax, "WHO Region", "Number of Records", "Reporting Record Count per WHO Region")
    ax.tick_params(axis="x", labelrotation=15)
    return _tight(fig)

# ── 10. VIOLIN PLOT ───────────────────────────────────────────────────────────
def violin_plot(df):
    data = df[["region_label","c_newinc"]].dropna()
    if data.empty: return _empty()
    regions = sorted(data["region_label"].unique())
    fig, ax = _fig(9,5)
    parts = ax.violinplot(
        [np.log1p(data[data["region_label"]==r]["c_newinc"].values) for r in regions],
        positions=range(len(regions)), showmedians=True, showextrema=True)
    for i,pc in enumerate(parts["bodies"]):
        pc.set_facecolor(PAL[i%len(PAL)]); pc.set_alpha(0.72); pc.set_edgecolor(BG)
    parts["cmedians"].set_color(TEXT); parts["cmedians"].set_linewidth(2)
    parts["cmins"].set_color(SUB); parts["cmaxes"].set_color(SUB); parts["cbars"].set_color(SUB)
    ax.set_xticks(range(len(regions)))
    ax.set_xticklabels(regions, rotation=20, ha="right", color=TEXT, fontsize=8.5)
    _ax(ax, "", "log(1 + New Cases)", "TB Case Probability Density by Region (Violin)")
    return _tight(fig)

# ── BONUS: AGE-SEX BAR ───────────────────────────────────────────────────────
def age_sex_bar(df):
    age_groups = ["014","1524","2534","3544","4554","5564","65"]
    labels     = ["0-14","15-24","25-34","35-44","45-54","55-64","65+"]
    mc = [f"newrel_m{g}" for g in age_groups if f"newrel_m{g}" in df.columns]
    fc = [f"newrel_f{g}" for g in age_groups if f"newrel_f{g}" in df.columns]
    if not mc or not fc: return _empty("Age-sex data not available")
    mv = df[mc].sum(skipna=True).values
    fv = df[fc].sum(skipna=True).values
    n  = min(len(mv),len(fv),len(labels))
    x  = np.arange(n); w = 0.38
    fig, ax = _fig(9,5)
    ax.bar(x-w/2, mv[:n], width=w, color=CYAN,  label="Male",   alpha=0.85, edgecolor=BG)
    ax.bar(x+w/2, fv[:n], width=w, color=PINK, label="Female", alpha=0.85, edgecolor=BG)
    ax.set_xticks(x); ax.set_xticklabels(labels[:n], color=TEXT)
    _ax(ax, "Age Group", "Total Cases", "TB Cases by Age Group and Sex")
    _fmt(ax)
    ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    return _tight(fig)

# ── BONUS: MULTI-LINE BY REGION ───────────────────────────────────────────────
def line_by_region(df):
    data = df.groupby(["year","region_label"])["c_newinc"].sum().reset_index().dropna()
    if data.empty: return _empty()
    fig, ax = _fig(10,5)
    for i,reg in enumerate(data["region_label"].unique()):
        sub = data[data["region_label"]==reg].sort_values("year")
        ax.plot(sub["year"], sub["c_newinc"], color=PAL[i%len(PAL)],
                lw=2.2, marker="o", ms=3, label=reg)
    _ax(ax, "Year", "New TB Cases", "TB Notifications Trend per WHO Region")
    _fmt(ax)
    ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    return _tight(fig)

# ── BONUS: BUBBLE CHART ───────────────────────────────────────────────────────
def bubble_chart(df):
    data = df.groupby("country").agg(
        new_cases=("c_newinc","sum"),
        dr_tb=("conf_rrmdr","sum"),
        hiv=("newrel_hivpos","sum")
    ).dropna().reset_index()
    data = data[data["new_cases"]>0].nlargest(40,"new_cases")
    if data.empty: return _empty()
    fig, ax = _fig(9,5.5)
    sizes = (data["new_cases"] / data["new_cases"].max() * 1500).clip(20,1500)
    sc = ax.scatter(data["new_cases"], data["dr_tb"],
                    s=sizes, c=data["hiv"],
                    cmap="cool", alpha=0.7, edgecolors=BG, linewidth=0.5)
    for _, row in data.nlargest(8,"new_cases").iterrows():
        ax.annotate(row["country"], (row["new_cases"], row["dr_tb"]),
                    color=TEXT, fontsize=6.5, alpha=0.9,
                    xytext=(4,4), textcoords="offset points")
    cbar = plt.colorbar(sc, ax=ax, shrink=0.8)
    cbar.ax.tick_params(colors=TEXT)
    cbar.set_label("TB-HIV Co-infections", color=SUB, fontsize=8)
    _ax(ax, "Total New Cases", "Drug-Resistant TB Cases",
        "Bubble Chart — New Cases vs DR-TB  (size = case burden, color = HIV+)")
    _fmt(ax,"x"); _fmt(ax,"y")
    return _tight(fig)

# ── BONUS: DR-TB LINE ─────────────────────────────────────────────────────────
def drtb_trend(df):
    data = df.groupby("year")[["conf_rrmdr","conf_mdr","all_conf_xdr"]].sum().reset_index().dropna(how="all")
    if data.empty: return _empty()
    fig, ax = _fig(10,4.5)
    for col, color, label in [
        ("conf_rrmdr", CYAN,   "RR-TB"),
        ("conf_mdr",   PINK,   "MDR-TB"),
        ("all_conf_xdr", GREEN,"XDR-TB"),
    ]:
        if col in data.columns:
            d = data[["year",col]].dropna()
            ax.plot(d["year"], d[col], color=color, lw=2.2,
                    marker="o", ms=3, label=label)
            ax.fill_between(d["year"], d[col], alpha=0.1, color=color)
    _ax(ax, "Year", "Cases", "Drug-Resistant TB Trend  (RR / MDR / XDR)")
    _fmt(ax)
    ax.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    return _tight(fig)
