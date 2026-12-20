
import io
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.feature_selection import SelectKBest, chi2, f_classif
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")

try:
    import openpyxl  # noqa: F401
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from imblearn.combine import SMOTEENN
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_SMOTEENN = True
except ImportError:
    HAS_SMOTEENN = False

# ==============================================================================
# PAGE CONFIG & HEADER
# ==============================================================================
st.set_page_config(page_title="Diabetes Prediction & Data Mining Studio", layout="wide")
st.title("Diabetes Prediction & Dynamic Data Mining Studio")
st.caption(
    "Explore, clean, visualize, preprocess, train ML & ensemble models, "
    "predict new records, and export results for any CSV or Excel dataset."
)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Load an uploaded CSV or Excel file and preserve NaN in text columns."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif name.endswith((".xlsx", ".xls")):
        if not HAS_OPENPYXL:
            raise ImportError("Excel support requires 'openpyxl'. Install it with: pip install openpyxl")
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError("Unsupported format. Please upload a .csv, .xlsx, or .xls file.")
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str))
    return df


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to Excel (.xlsx) bytes when openpyxl is installed."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
    return buf.getvalue()


def fig_to_png_bytes(fig) -> bytes:
    """Convert a Matplotlib figure into PNG bytes for downloading."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def draw_heatmap(ax, matrix_df: pd.DataFrame, title: str, fmt: str = ".2f", cmap: str = "YlGnBu"):
    """Draw an annotated heatmap using pure Matplotlib (no seaborn needed)."""
    vals = matrix_df.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(matrix_df.columns)))
    ax.set_yticks(np.arange(len(matrix_df.index)))
    ax.set_xticklabels([str(c) for c in matrix_df.columns], rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels([str(r) for r in matrix_df.index], fontsize=8.5)
    if vals.size <= 100:
        vmax = np.nanmax(vals) if np.any(~np.isnan(vals)) else 1.0
        vmin = np.nanmin(vals) if np.any(~np.isnan(vals)) else 0.0
        mid = (vmax + vmin) / 2.0
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                if not np.isnan(v):
                    txt_color = "white" if v > mid else "#1F2937"
                    ax.text(j, i, format(v, fmt), ha="center", va="center", color=txt_color, fontsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def make_onehot_encoder():
    """Create OneHotEncoder compatible with both old and new scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


# ==============================================================================
# SIDEBAR — UPLOAD & RESET
# ==============================================================================
with st.sidebar:
    st.header("Dataset Input")
    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx", "xls"],
    )
    if uploaded_file is not None:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("file_id") != file_id:
            try:
                raw_df = load_uploaded_file(uploaded_file)
                st.session_state["raw_data"] = raw_df.copy()
                st.session_state["data"] = raw_df.copy()
                st.session_state["file_id"] = file_id
                st.session_state.pop("modeling_results", None)
                st.success(f"Loaded {uploaded_file.name} ({raw_df.shape[0]:,} x {raw_df.shape[1]})")
            except Exception as exc:
                st.error(f"Error loading file: {exc}")
                st.stop()

        if st.button("Reset to Original Data"):
            st.session_state["data"] = st.session_state["raw_data"].copy()
            st.session_state.pop("modeling_results", None)
            st.rerun()

    st.markdown("---")
    st.markdown(
        "**Team Members:**\n"
        "- Farah Alaa El-Din Fathy\n"
        "- Dalal Mohamed Abdelrahman\n"
        "- Sarah Hassan Mohamed\n\n"
        "**TA:** Eng. Fares Diab (Year 4)"
    )

if "data" not in st.session_state:
    st.info("Upload a CSV or Excel file from the sidebar to start.")
    st.stop()

data = st.session_state["data"]
numeric_cols_all = data.select_dtypes(include=np.number).columns.tolist()
cat_cols_all = [c for c in data.columns if c not in numeric_cols_all]

# ==============================================================================
# TABS
# ==============================================================================
tab_dash, tab_clean, tab_eda, tab_viz, tab_prep, tab_ml, tab_pred = st.tabs([
    "1. Dashboard",
    "2. Cleaning",
    "3. EDA",
    "4. Visualization",
    "5. Preprocessing",
    "6. ML & Ensemble",
    "7. Predict & Export",
])

# ==============================================================================
# TAB 1: DASHBOARD & EXPLORER
# ==============================================================================
with tab_dash:
    st.subheader("Dataset Overview & Key Indicators")

    total_cells = max(1, data.shape[0] * data.shape[1])
    missing_total = int(data.isna().sum().sum())
    dup_total = int(data.duplicated().sum())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Rows", f"{data.shape[0]:,}")
    k2.metric("Columns", f"{data.shape[1]}")
    k3.metric("Missing Cells", f"{missing_total:,}", f"{missing_total / total_cells * 100:.2f}%")
    k4.metric("Duplicates", f"{dup_total:,}")
    k5.metric("Numeric Cols", f"{len(numeric_cols_all)}")
    k6.metric("Categorical Cols", f"{len(cat_cols_all)}")

    st.markdown("#### Preview Records")
    preview_mode = st.radio("View", ["Head", "Tail", "Custom"], horizontal=True)
    if preview_mode == "Head":
        st.dataframe(data.head(10))
    elif preview_mode == "Tail":
        st.dataframe(data.tail(10))
    else:
        n_rows = st.slider("Rows to display", 1, min(200, max(1, len(data))), min(20, max(1, len(data))))
        st.dataframe(data.head(n_rows))

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Column Schema")
        schema_df = pd.DataFrame({
            "Column": data.columns,
            "Type": data.dtypes.astype(str).values,
            "Non-Null": data.notna().sum().values,
            "Missing": data.isna().sum().values,
            "Unique": data.nunique(dropna=True).values,
        })
        st.dataframe(schema_df)
    with c_right:
        st.markdown("#### Descriptive Statistics")
        if numeric_cols_all:
            desc = data[numeric_cols_all].agg(["count", "mean", "median", "std", "min", "max", "skew"]).T
            modes = data[numeric_cols_all].mode()
            if not modes.empty:
                desc["mode"] = modes.iloc[0]
            st.dataframe(desc.round(3))
        else:
            st.info("No numeric columns found.")

    st.markdown("#### Automatic Data Quality Report")
    if st.checkbox("Generate Quality Report", value=False):
        lines = [
            "# Data Quality Report",
            f"- Rows: {data.shape[0]:,}",
            f"- Columns: {data.shape[1]}",
            f"- Missing Cells: {missing_total:,} ({missing_total / total_cells * 100:.2f}%)",
            f"- Duplicate Rows: {dup_total:,}",
            "",
            "## Missing by Column",
        ]
        for c in data.columns:
            mc = int(data[c].isna().sum())
            if mc > 0:
                lines.append(f"- `{c}`: {mc:,}")
        if missing_total == 0:
            lines.append("- None (0 missing values)")
        lines.append("")
        lines.append("## Potential Outliers (IQR 1.5x)")
        for c in numeric_cols_all:
            ser = data[c].dropna()
            if not ser.empty:
                q1, q3 = ser.quantile(0.25), ser.quantile(0.75)
                iqr = q3 - q1
                cnt = int(((ser < q1 - 1.5 * iqr) | (ser > q3 + 1.5 * iqr)).sum())
                lines.append(f"- `{c}`: {cnt:,} outlier(s) [min={ser.min():.2f}, max={ser.max():.2f}]")
        report_md = "\n".join(lines)
        st.markdown(report_md)
        st.download_button(
            "Download Quality Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="data_quality_report.md",
            mime="text/markdown",
        )

# ==============================================================================
# TAB 2: DATA CLEANING
# ==============================================================================
with tab_clean:
    st.subheader("Data Quality Inspection & Cleaning")
    ca, cb = st.columns(2)

    with ca:
        st.markdown("#### Type & Text Cleaning")
        clean_opt = st.selectbox(
            "Choose action",
            [
                "Convert purely numeric text columns",
                "Inspect unique values (categorical)",
                "Normalize text whitespace & case",
            ],
        )
        if clean_opt == "Convert purely numeric text columns":
            if st.button("Convert Numeric Columns"):
                converted = []
                for col in data.select_dtypes(include="object").columns:
                    nn = data[col].notna().sum()
                    num_ser = pd.to_numeric(data[col], errors="coerce")
                    if nn > 0 and num_ser.notna().sum() == nn:
                        data[col] = num_ser
                        converted.append(col)
                st.session_state["data"] = data
                st.success(f"Converted: {converted}" if converted else "No purely numeric text columns found.")
        elif clean_opt == "Inspect unique values (categorical)":
            if cat_cols_all:
                sel_c = st.selectbox("Column", cat_cols_all, key="cln_uniq")
                st.dataframe(data[sel_c].value_counts(dropna=False).rename("count"))
            else:
                st.info("No categorical columns.")
        else:
            mode = st.radio("Text format", ["lowercase", "Title Case"], horizontal=True)
            if st.button("Apply Text Normalization"):
                for col in cat_cols_all:
                    cln = data[col].where(data[col].isna(), data[col].astype(str).str.strip())
                    data[col] = cln.where(cln.isna(), cln.str.lower() if mode == "lowercase" else cln.str.title())
                st.session_state["data"] = data
                st.success("Text columns normalized.")
                st.rerun()

        st.markdown("#### Duplicate Rows")
        dup_count = int(data.duplicated().sum())
        st.write(f"Exact duplicates: **{dup_count:,}**")
        if st.checkbox("Show duplicate preview") and dup_count > 0:
            st.dataframe(data[data.duplicated(keep="first")].head(50))
        if st.button("Drop Duplicate Rows", disabled=(dup_count == 0)):
            data = data.drop_duplicates().reset_index(drop=True)
            st.session_state["data"] = data
            st.success(f"Dropped {dup_count:,} duplicates.")
            st.rerun()

    with cb:
        st.markdown("#### Missing Values")
        miss_s = data.isna().sum()
        miss_df = pd.DataFrame({"Missing": miss_s, "Missing %": (data.isna().mean() * 100).round(2)})
        miss_df = miss_df[miss_df["Missing"] > 0]
        if miss_df.empty:
            st.success("No missing values in the dataset.")
        else:
            st.dataframe(miss_df)

        m_col = st.selectbox("Column to fill", data.columns)
        m_strat = st.selectbox("Strategy", ["mean", "median", "mode"])
        if st.button("Apply Missing Value Fill"):
            if m_strat in ("mean", "median") and not pd.api.types.is_numeric_dtype(data[m_col]):
                st.warning("Mean/median require a numeric column. Choose 'mode'.")
            else:
                if m_strat == "mean":
                    val = data[m_col].mean()
                elif m_strat == "median":
                    val = data[m_col].median()
                else:
                    modes = data[m_col].mode()
                    val = modes.iloc[0] if not modes.empty else None
                if val is not None:
                    data[m_col] = data[m_col].fillna(val)
                    st.session_state["data"] = data
                    st.success(f"Filled `{m_col}` with {m_strat} ({val}).")
                    st.rerun()

        st.markdown("#### Drop Columns / NaN Rows")
        drop_cols = st.multiselect("Columns to drop", data.columns)
        if st.button("Drop Selected Columns") and drop_cols:
            data = data.drop(columns=drop_cols)
            st.session_state["data"] = data
            st.rerun()

        na_cols = st.multiselect("Drop rows with NaN in", data.columns)
        if st.button("Drop NaN Rows") and na_cols:
            data = data.dropna(subset=na_cols).reset_index(drop=True)
            st.session_state["data"] = data
            st.rerun()

    st.markdown("---")
    st.markdown("#### Outlier Detection (IQR & Z-Score)")
    if numeric_cols_all:
        o_method = st.radio("Method", ["IQR (1.5 x IQR)", "Z-Score (|z| > 3)"], horizontal=True)
        out_rows = []
        for c in numeric_cols_all:
            ser = data[c].dropna()
            if ser.empty:
                continue
            if o_method.startswith("IQR"):
                q1, q3 = ser.quantile(0.25), ser.quantile(0.75)
                iqr = q3 - q1
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                cnt = int(((ser < low) | (ser > high)).sum())
                out_rows.append({"Column": c, "Q1": round(q1, 2), "Q3": round(q3, 2), "IQR": round(iqr, 2),
                                 "Lower": round(low, 2), "Upper": round(high, 2), "Outliers": cnt})
            else:
                std = ser.std()
                cnt = 0 if (std == 0 or np.isnan(std)) else int((np.abs((ser - ser.mean()) / std) > 3).sum())
                out_rows.append({"Column": c, "Mean": round(ser.mean(), 2), "Std": round(std, 2), "Outliers": cnt})
        st.dataframe(pd.DataFrame(out_rows))

# ==============================================================================
# TAB 3: EDA
# ==============================================================================
with tab_eda:
    st.subheader("Exploratory Data Analysis (EDA)")

    if cat_cols_all and numeric_cols_all:
        st.markdown("#### Group-By & Aggregation")
        g1, g2 = st.columns(2)
        g_col = g1.selectbox("Group by (categorical)", cat_cols_all)
        a_col = g2.selectbox(
            "Numeric column",
            numeric_cols_all,
            index=numeric_cols_all.index("diabetes") if "diabetes" in numeric_cols_all else 0,
        )
        grp = data.groupby(g_col, dropna=False)[a_col].agg(
            count="count", mean="mean", median="median", min="min", max="max"
        ).sort_values("mean", ascending=False)
        st.dataframe(grp.round(4))

        fig_g, ax_g = plt.subplots(figsize=(8, 3.6))
        grp["mean"].head(12).sort_values().plot(kind="barh", color="#0F4C5C", ax=ax_g)
        ax_g.set_xlabel(f"Mean {a_col}")
        ax_g.set_title(f"Mean {a_col} by {g_col}")
        ax_g.spines["top"].set_visible(False)
        ax_g.spines["right"].set_visible(False)
        st.pyplot(fig_g)
        plt.close(fig_g)

    st.markdown("#### Correlation Matrix & Heatmap")
    if len(numeric_cols_all) >= 2:
        corr = data[numeric_cols_all].corr()
        st.dataframe(corr.round(3))
        fig_c, ax_c = plt.subplots(figsize=(8.5, 5.5))
        draw_heatmap(ax_c, corr, "Correlation Heatmap", fmt=".2f", cmap="YlGnBu")
        fig_c.tight_layout()
        st.pyplot(fig_c)
        plt.close(fig_c)

    if len(cat_cols_all) >= 2 and numeric_cols_all:
        st.markdown("#### Multivariate Heatmap (2 Categories x Target Mean)")
        m1, m2, m3 = st.columns(3)
        mr = m1.selectbox("Row category", cat_cols_all, index=0, key="mv_r")
        mc = m2.selectbox("Column category", cat_cols_all, index=min(1, len(cat_cols_all) - 1), key="mv_c")
        mv = m3.selectbox(
            "Numeric target",
            numeric_cols_all,
            index=numeric_cols_all.index("diabetes") if "diabetes" in numeric_cols_all else 0,
            key="mv_v",
        )
        if mr != mc:
            piv = data.pivot_table(index=mr, columns=mc, values=mv, aggfunc="mean")
            fig_m, ax_m = plt.subplots(figsize=(8.5, 4))
            draw_heatmap(ax_m, piv, f"Mean {mv} by {mr} x {mc}", fmt=".2f", cmap="YlOrRd")
            fig_m.tight_layout()
            st.pyplot(fig_m)
            plt.close(fig_m)

# ==============================================================================
# TAB 4: VISUALIZATION (PURE MATPLOTLIB — NO SEABORN NEEDED)
# ==============================================================================
with tab_viz:
    st.subheader("Interactive Visualization Builder")

    plot_df = data.copy()
    with st.expander("Optional Filter"):
        if cat_cols_all:
            fc = st.selectbox("Filter column", ["None"] + cat_cols_all)
            if fc != "None":
                uvals = plot_df[fc].dropna().unique().tolist()
                keep = st.multiselect(f"Keep values in {fc}", uvals, default=uvals)
                if keep:
                    plot_df = plot_df[plot_df[fc].isin(keep)]

    ctype = st.selectbox(
        "Chart Type",
        ["Histogram", "Bar Chart", "Pie Chart", "Box Plot", "Scatter Plot", "Line Chart", "Count Plot", "Correlation Heatmap"],
    )

    fig_v, ax_v = plt.subplots(figsize=(8.5, 4.5))
    drawn = False

    if ctype == "Histogram" and numeric_cols_all:
        cx = st.selectbox("Column", numeric_cols_all, key="vh")
        bins = st.slider("Bins", 5, 50, 20)
        ax_v.hist(plot_df[cx].dropna(), bins=bins, color="#0F4C5C", edgecolor="white")
        ax_v.set_xlabel(cx)
        ax_v.set_ylabel("Frequency")
        ax_v.set_title(f"Histogram of {cx}")
        drawn = True

    elif ctype == "Bar Chart":
        cx = st.selectbox("X column", list(plot_df.columns), key="vbx")
        cy = st.selectbox("Y column (mean)", ["Count"] + numeric_cols_all, key="vby")
        if cy == "Count":
            plot_df[cx].astype(str).value_counts().head(15).plot(kind="bar", color="#0F4C5C", ax=ax_v)
            ax_v.set_ylabel("Count")
            ax_v.set_title(f"Count by {cx}")
        else:
            plot_df.groupby(cx)[cy].mean().sort_values(ascending=False).head(15).plot(kind="bar", color="#2A9D8F", ax=ax_v)
            ax_v.set_ylabel(f"Mean {cy}")
            ax_v.set_title(f"Mean {cy} by {cx}")
        plt.xticks(rotation=30, ha="right")
        drawn = True

    elif ctype == "Pie Chart":
        cp = st.selectbox("Column", list(plot_df.columns), key="vp")
        vc = plot_df[cp].astype(str).value_counts().head(8)
        ax_v.pie(vc.values, labels=vc.index, autopct="%1.1f%%", startangle=90)
        ax_v.set_title(f"Distribution of {cp}")
        drawn = True

    elif ctype == "Box Plot" and numeric_cols_all:
        cy = st.selectbox("Numeric column", numeric_cols_all, key="vboy")
        cg = st.selectbox("Group by (optional)", ["None"] + list(plot_df.columns), key="vbox")
        if cg != "None" and plot_df[cg].nunique() <= 8:
            groups = [plot_df.loc[plot_df[cg] == k, cy].dropna().values for k in plot_df[cg].dropna().unique()]
            labels = [str(k) for k in plot_df[cg].dropna().unique()]
            ax_v.boxplot(groups, labels=labels)
            ax_v.set_title(f"{cy} by {cg}")
        else:
            ax_v.boxplot(plot_df[cy].dropna().values)
            ax_v.set_title(f"Box Plot of {cy}")
        ax_v.set_ylabel(cy)
        drawn = True

    elif ctype == "Scatter Plot" and len(numeric_cols_all) >= 2:
        cx = st.selectbox("X axis", numeric_cols_all, index=0, key="vsx")
        cy = st.selectbox("Y axis", numeric_cols_all, index=min(1, len(numeric_cols_all) - 1), key="vsy")
        samp = plot_df.sample(min(4000, len(plot_df)), random_state=42)
        ax_v.scatter(samp[cx], samp[cy], alpha=0.45, color="#0F4C5C", s=14)
        ax_v.set_xlabel(cx)
        ax_v.set_ylabel(cy)
        ax_v.set_title(f"{cx} vs {cy}")
        drawn = True

    elif ctype == "Line Chart" and numeric_cols_all:
        cy = st.selectbox("Column", numeric_cols_all, key="vl")
        ser = plot_df[cy].dropna().reset_index(drop=True).head(300)
        ax_v.plot(ser.index, ser.values, color="#0F4C5C", linewidth=1.5)
        ax_v.set_xlabel("Record Index (first 300)")
        ax_v.set_ylabel(cy)
        ax_v.set_title(f"Line Chart of {cy}")
        drawn = True

    elif ctype == "Count Plot":
        cc = st.selectbox("Column", list(plot_df.columns), key="vcnt")
        vc = plot_df[cc].astype(str).value_counts().head(12)
        ax_v.bar(vc.index, vc.values, color="#2A9D8F")
        plt.xticks(rotation=30, ha="right")
        ax_v.set_ylabel("Count")
        ax_v.set_title(f"Count Plot of {cc}")
        drawn = True

    elif ctype == "Correlation Heatmap" and len(numeric_cols_all) >= 2:
        draw_heatmap(ax_v, plot_df[numeric_cols_all].corr(), "Correlation Heatmap", fmt=".2f", cmap="YlGnBu")
        drawn = True

    if drawn:
        fig_v.tight_layout()
        st.pyplot(fig_v)
        st.download_button(
            "Download Chart (PNG)",
            data=fig_to_png_bytes(fig_v),
            file_name=f"{ctype.lower().replace(' ', '_')}.png",
            mime="image/png",
        )
    else:
        st.info("Not enough suitable columns for this chart.")
    plt.close(fig_v)

# ==============================================================================
# TAB 5: PREPROCESSING & FEATURE ENGINEERING
# ==============================================================================
with tab_prep:
    st.subheader("Data Preprocessing & Feature Engineering")
    st.info(
        "The **ML & Ensemble** tab already applies imputation, scaling, and One-Hot Encoding inside "
        "a leak-free Pipeline. Use these buttons only if you want to modify the dataset directly."
    )
    p1, p2 = st.columns(2)
    with p1:
        oh_cols = st.multiselect("One-Hot Encode columns", cat_cols_all)
        if st.button("Apply One-Hot Encoding") and oh_cols:
            data = pd.get_dummies(data, columns=oh_cols, dtype=int)
            st.session_state["data"] = data
            st.rerun()

        rem_cats = [c for c in cat_cols_all if c in data.columns]
        lb_cols = st.multiselect("Label Encode columns", rem_cats)
        if st.button("Apply Label Encoding") and lb_cols:
            for col in lb_cols:
                data[col] = LabelEncoder().fit_transform(data[col].astype(str))
            st.session_state["data"] = data
            st.rerun()

    with p2:
        sc_cols = st.multiselect("Scale numeric columns", numeric_cols_all)
        sc_type = st.radio("Scaler", ["StandardScaler", "MinMaxScaler"], horizontal=True)
        if st.button("Apply Scaling") and sc_cols:
            scaler = StandardScaler() if sc_type == "StandardScaler" else MinMaxScaler()
            data[sc_cols] = scaler.fit_transform(data[sc_cols].fillna(data[sc_cols].median()))
            st.session_state["data"] = data
            st.rerun()

    if numeric_cols_all:
        st.markdown("#### Quick Feature Engineering (Threshold Flag)")
        f1, f2, f3 = st.columns(3)
        f_col = f1.selectbox("Source numeric column", numeric_cols_all, key="fe_c")
        f_thr = f2.number_input("Threshold", value=float(data[f_col].median()))
        f_name = f3.text_input("New column name", value=f"{f_col}_high_flag")
        if st.button("Create Binary Flag"):
            data[f_name] = (data[f_col] >= f_thr).astype(int)
            st.session_state["data"] = data
            st.success(f"Added `{f_name}`.")
            st.rerun()

# ==============================================================================
# TAB 6: ML & ENSEMBLE LEARNING
# ==============================================================================
with tab_ml:
    st.subheader("Machine Learning & Ensemble Comparison")
    all_cols = list(data.columns)
    if len(all_cols) < 2:
        st.warning("Need at least 2 columns.")
    else:
        def_idx = all_cols.index("diabetes") if "diabetes" in all_cols else len(all_cols) - 1
        target_col = st.selectbox("Target Column (y)", options=all_cols, index=def_idx)
        cand_feats = [c for c in all_cols if c != target_col]
        feature_cols = st.multiselect("Feature Columns (X)", options=cand_feats, default=cand_feats)

        if feature_cols:
            avail_models = [
                "Logistic Regression",
                "Decision Tree",
                "Random Forest (Bagging)",
                "Gradient Boosting (Boosting)",
                "Bagging",
                "KNN",
                "SVM",
            ]
            if HAS_XGB:
                avail_models.append("XGBoost")

            sel_models = st.multiselect(
                "Models to train (uncheck SVM for faster demos)",
                options=avail_models,
                default=["Logistic Regression", "Decision Tree", "Random Forest (Bagging)", "Gradient Boosting (Boosting)"],
            )

            c1, c2, c3, c4 = st.columns(4)
            test_size = c1.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
            cv_splits = c2.slider("CV Folds", 2, 5, 3)
            k_input = c3.number_input("Top K Features", min_value=1, max_value=200, value=30)
            scoring_metric = c4.selectbox("GridSearch Scoring", ["f1_weighted", "f1", "roc_auc", "accuracy"])

            o1, o2, o3 = st.columns(3)
            scaler_choice = o1.selectbox("Scaler", ["StandardScaler (f_classif)", "MinMaxScaler (chi2)"])
            use_smoteenn_in = o2.checkbox("Use SMOTEENN", value=False, disabled=not HAS_SMOTEENN)
            sample_cap = o3.number_input("Sample limit (0 = all rows)", min_value=0, max_value=len(data), value=0, step=1000)

            if st.button("Run Modeling", type="primary", disabled=(len(sel_models) == 0)):
                try:
                    wdf = data[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
                    if sample_cap and 0 < sample_cap < len(wdf):
                        wdf = wdf.sample(int(sample_cap), random_state=42)

                    X = wdf[feature_cols].replace([np.inf, -np.inf], np.nan)
                    empty_c = X.columns[X.isna().all()].tolist()
                    if empty_c:
                        X = X.drop(columns=empty_c)

                    t_enc = LabelEncoder()
                    y = t_enc.fit_transform(wdf[target_col].astype(str))
                    classes = t_enc.classes_
                    is_bin = len(classes) == 2

                    if len(classes) < 2:
                        st.error("Target needs at least 2 classes.")
                        st.stop()

                    num_c = X.select_dtypes(include="number").columns.tolist()
                    cat_c = [c for c in X.columns if c not in num_c]
                    for col in cat_c:
                        X[col] = X[col].where(X[col].isna(), X[col].astype(str))

                    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
                    tr_cnt = pd.Series(y_tr).value_counts()
                    act_cv = min(int(cv_splits), int(tr_cnt.min()))

                    transformers = []
                    if num_c:
                        sc = StandardScaler() if scaler_choice.startswith("StandardScaler") else MinMaxScaler()
                        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", sc)]), num_c))
                    if cat_c:
                        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", make_onehot_encoder())]), cat_c))
                    pre = ColumnTransformer(transformers=transformers)

                    n_feats = pre.fit_transform(X_tr).shape[1]
                    k_eff = min(int(k_input), n_feats)
                    score_fn = f_classif if scaler_choice.startswith("StandardScaler") else chi2

                    use_smote = bool(use_smoteenn_in and HAS_SMOTEENN)
                    smote_k = 5
                    if use_smote:
                        min_fold = int(np.floor(tr_cnt.min() * (act_cv - 1) / act_cv))
                        if min_fold < 2:
                            use_smote = False
                        else:
                            smote_k = max(1, min(5, min_fold - 1))

                    def make_pipe(clf):
                        if use_smote:
                            return ImbPipeline([
                                ("pre", pre),
                                ("smote", SMOTEENN(smote=SMOTE(k_neighbors=smote_k, random_state=42), random_state=42)),
                                ("sel", SelectKBest(score_func=score_fn, k=k_eff)),
                                ("clf", clf),
                            ])
                        return Pipeline([
                            ("pre", pre),
                            ("sel", SelectKBest(score_func=score_fn, k=k_eff)),
                            ("clf", clf),
                        ])

                    defs = {
                        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"), {"clf__C": [0.1, 1, 10]}),
                        "Decision Tree": (DecisionTreeClassifier(random_state=42, class_weight="balanced"), {"clf__max_depth": [5, 10, None]}),
                        "Random Forest (Bagging)": (RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=1), {"clf__n_estimators": [50, 100]}),  # n_jobs=1 avoids Streamlit/Windows issues
                        "Gradient Boosting (Boosting)": (GradientBoostingClassifier(random_state=42), {"clf__n_estimators": [50, 100]}),
                        "Bagging": (BaggingClassifier(random_state=42, n_jobs=1), {"clf__n_estimators": [15, 30]}),
                        "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7]}),
                        "SVM": (SVC(probability=True, random_state=42, class_weight="balanced"), {"clf__C": [0.1, 1]}),
                    }
                    if HAS_XGB:
                        defs["XGBoost"] = (XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1), {"clf__n_estimators": [50, 100]})

                    act_score = scoring_metric if (is_bin or scoring_metric not in ("f1", "roc_auc")) else "f1_weighted"
                    cv = StratifiedKFold(n_splits=act_cv, shuffle=True, random_state=42)
                    best_models, cv_rows = {}, []
                    prog = st.progress(0)

                    with st.spinner("Training models..."):
                        for i, name in enumerate(sel_models):
                            clf, grid_p = defs[name]
                            grid = GridSearchCV(make_pipe(clf), grid_p, cv=cv, scoring=act_score, n_jobs=1)
                            grid.fit(X_tr, y_tr)
                            best_models[name] = grid.best_estimator_
                            cv_rows.append({"Model": name, f"Best CV ({act_score})": round(float(grid.best_score_), 4), "Params": str(grid.best_params_)})
                            prog.progress((i + 1) / len(sel_models))

                    ens_list = [(f"m{i}", clone(best_models[m])) for i, m in enumerate(best_models)
                                if m in ("Random Forest (Bagging)", "Gradient Boosting (Boosting)", "XGBoost", "Bagging")]
                    if len(ens_list) >= 2:
                        try:
                            vote = VotingClassifier(estimators=ens_list, voting="soft", n_jobs=1)
                            vote.fit(X_tr, y_tr)
                            best_models["Voting Ensemble (Soft)"] = vote
                        except Exception:
                            pass

                    eval_rows, reports, cms, rocs = [], {}, {}, {}
                    labels = np.arange(len(classes))
                    tnames = [str(c) for c in classes]
                    avg = "binary" if is_bin else "weighted"

                    for name, mdl in best_models.items():
                        pr = mdl.predict(X_te)
                        row = {
                            "Model": name,
                            "Accuracy": round(float(accuracy_score(y_te, pr)), 4),
                            "Precision": round(float(precision_score(y_te, pr, average=avg, zero_division=0)), 4),
                            "Recall": round(float(recall_score(y_te, pr, average=avg, zero_division=0)), 4),
                            "F1-score": round(float(f1_score(y_te, pr, average=avg, zero_division=0)), 4),
                        }
                        if is_bin and hasattr(mdl, "predict_proba"):
                            probs = mdl.predict_proba(X_te)[:, 1]
                            row["ROC-AUC"] = round(float(roc_auc_score(y_te, probs)), 4)
                            row["PR-AUC"] = round(float(average_precision_score(y_te, probs)), 4)
                            rocs[name] = (y_te, probs)
                        eval_rows.append(row)
                        reports[name] = classification_report(y_te, pr, labels=labels, target_names=tnames, digits=4, zero_division=0)
                        cms[name] = confusion_matrix(y_te, pr, labels=labels)

                    edf = pd.DataFrame(eval_rows).sort_values("F1-score", ascending=False).reset_index(drop=True)
                    st.session_state["modeling_results"] = {
                        "cv": pd.DataFrame(cv_rows), "eval": edf, "reports": reports, "cms": cms, "rocs": rocs,
                        "models": best_models, "best": edf.iloc[0]["Model"], "features": list(X.columns),
                        "num_c": num_c, "cat_c": cat_c, "target": target_col, "enc": t_enc, "classes": tnames,
                        "is_bin": is_bin, "tr_shape": X_tr.shape, "te_shape": X_te.shape,
                    }
                    st.success("Modeling finished successfully!")
                except Exception as exc:
                    st.error(f"Modeling error: {exc}")

        res = st.session_state.get("modeling_results")
        if res is not None:
            st.markdown("---")
            st.markdown(f"### Best Model (by F1-score): **{res['best']}**")
            st.dataframe(res["eval"])
            st.dataframe(res["cv"])

            mcols = [c for c in ["Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"] if c in res["eval"].columns]
            fig_cmp, ax_cmp = plt.subplots(figsize=(8.5, 3.8))
            res["eval"].set_index("Model")[mcols].plot(kind="bar", ax=ax_cmp)
            ax_cmp.set_ylim(0, 1.1)
            ax_cmp.set_title("Model Comparison")
            plt.xticks(rotation=20, ha="right")
            ax_cmp.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(mcols), frameon=False)
            st.pyplot(fig_cmp)
            plt.close(fig_cmp)

            rl, rr = st.columns(2)
            with rl:
                sm = st.selectbox("Inspect model", options=list(res["reports"].keys()))
                st.code(res["reports"][sm], language="text")
                fig_cm, ax_cm = plt.subplots(figsize=(5, 3.8))
                ConfusionMatrixDisplay(res["cms"][sm], display_labels=res["classes"]).plot(ax=ax_cm, cmap="Blues", colorbar=False)
                ax_cm.set_title(f"Confusion Matrix - {sm}")
                st.pyplot(fig_cm)
                plt.close(fig_cm)
            with rr:
                if res["is_bin"] and res["rocs"]:
                    fig_r, ax_r = plt.subplots(figsize=(5.5, 4.2))
                    for mn, (yt, yp) in res["rocs"].items():
                        fpr, tpr, _ = roc_curve(yt, yp)
                        ax_r.plot(fpr, tpr, label=f"{mn} ({roc_auc_score(yt, yp):.3f})")
                    ax_r.plot([0, 1], [0, 1], "k--", label="Random")
                    ax_r.set_xlabel("False Positive Rate")
                    ax_r.set_ylabel("True Positive Rate")
                    ax_r.set_title("ROC Curves")
                    ax_r.legend(fontsize=8)
                    st.pyplot(fig_r)
                    plt.close(fig_r)

# ==============================================================================
# TAB 7: PREDICT & EXPORT
# ==============================================================================
with tab_pred:
    st.subheader("Export & Prediction")

    st.markdown("#### 1. Export Cleaned Dataset")
    e1, e2 = st.columns(2)
    e1.download_button(
        "Download Cleaned CSV",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_dataset.csv",
        mime="text/csv",
    )
    if HAS_OPENPYXL:
        e2.download_button(
            "Download Cleaned Excel (.xlsx)",
            data=to_excel_bytes(data),
            file_name="cleaned_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        e2.info("Install `openpyxl` for Excel export.")

    res = st.session_state.get("modeling_results")
    if res is None:
        st.info("Train models in **Tab 6 (ML & Ensemble)** to unlock predictions and model downloads.")
    else:
        bname = res["best"]
        bmdl = res["models"][bname]
        enc = res["enc"]

        st.markdown("#### 2. Export Model & Evaluation")
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Evaluation Table (CSV)",
            data=res["eval"].to_csv(index=False).encode("utf-8"),
            file_name="model_evaluation.csv",
            mime="text/csv",
        )
        mbuf = io.BytesIO()
        if HAS_JOBLIB:
            joblib.dump(bmdl, mbuf)
            ext = "joblib"
        else:
            pickle.dump(bmdl, mbuf)
            ext = "pkl"
        mbuf.seek(0)
        d2.download_button(
            f"Download Best Model ({bname}) .{ext}",
            data=mbuf.getvalue(),
            file_name=f"best_model.{ext}",
            mime="application/octet-stream",
        )

        st.markdown("#### 3. Single-Record Prediction")
        with st.form("pred_form"):
            inp = {}
            grid = st.columns(3)
            for i, feat in enumerate(res["features"]):
                box = grid[i % 3]
                if feat in res["num_c"]:
                    med = float(data[feat].dropna().median()) if feat in data.columns and not data[feat].dropna().empty else 0.0
                    inp[feat] = box.number_input(feat, value=med)
                else:
                    opts = data[feat].dropna().astype(str).unique().tolist() if feat in data.columns else ["Unknown"]
                    inp[feat] = box.selectbox(feat, options=opts)
            go = st.form_submit_button("Predict", type="primary")
        if go:
            pdf = pd.DataFrame([inp])
            pidx = int(bmdl.predict(pdf)[0])
            st.success(f"Predicted `{res['target']}`: **{enc.inverse_transform([pidx])[0]}**")
            if hasattr(bmdl, "predict_proba"):
                prb = bmdl.predict_proba(pdf)[0]
                st.dataframe(pd.DataFrame({"Class": res["classes"], "Probability": np.round(prb, 4)}))

        st.markdown("#### 4. Batch Prediction")
        nf = st.file_uploader("Upload new CSV/Excel for prediction", type=["csv", "xlsx", "xls"], key="batch")
        if nf is not None:
            try:
                bdf = load_uploaded_file(nf)
                miss = [c for c in res["features"] if c not in bdf.columns]
                if miss:
                    st.error(f"Missing required columns: {miss}")
                else:
                    out = bdf.copy()
                    out[f"predicted_{res['target']}"] = enc.inverse_transform(bmdl.predict(bdf[res["features"]]))
                    if hasattr(bmdl, "predict_proba") and res["is_bin"]:
                        out["positive_probability"] = np.round(bmdl.predict_proba(bdf[res["features"]])[:, 1], 4)
                    st.dataframe(out.head(20))
                    st.download_button(
                        "Download Predictions (CSV)",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name="batch_predictions.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Batch error: {exc}")
