"""
core.py: logika analisis untuk Dashboard Seleksi Variabel Regresi Logistik
(Genetic Algorithm, Simulated Annealing, Hybrid GA-SA).

Isinya sama dengan notebook final-gallstone-ksi-eas-1.ipynb, dikemas sebagai fungsi
agar bisa dipakai oleh app.py (Streamlit). File ini tidak bergantung pada Streamlit.
"""
import io
import re
import zipfile
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
import sklearn

_SK_VER = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

GALLSTONE_TARGET = "Gallstone Status"


# =====================================================================
# 1. MEMBACA DATA
# =====================================================================
def read_xlsx_any(src):
    """Baca xlsx biasa maupun 'Strict Open XML' (yang gagal dibaca openpyxl).
    `src` boleh berupa path atau bytes."""
    raw = src if isinstance(src, (bytes, bytearray)) else open(src, "rb").read()
    try:
        df = pd.read_excel(io.BytesIO(raw))
        if df.shape[1] > 0:
            return df
    except Exception:
        pass
    z = zipfile.ZipFile(io.BytesIO(raw))
    names = z.namelist()
    shared = []
    if "xl/sharedStrings.xml" in names:
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        ns = root.tag.split("}")[0] + "}"
        for si in root.iter(ns + "si"):
            shared.append("".join(t.text or "" for t in si.iter(ns + "t")))
    sheet = sorted(n for n in names if n.startswith("xl/worksheets/sheet"))[0]
    root = ET.fromstring(z.read(sheet))
    ns = root.tag.split("}")[0] + "}"

    def col_idx(ref):
        n = 0
        for ch in re.match(r"[A-Z]+", ref).group():
            n = n * 26 + (ord(ch) - 64)
        return n - 1

    rows = {}
    for r in root.iter(ns + "row"):
        ri = int(r.get("r")) - 1
        for c in r.iter(ns + "c"):
            v, t = c.find(ns + "v"), c.get("t")
            if t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(ns + "t"))
            elif v is None:
                continue
            elif t == "s":
                val = shared[int(v.text)]
            elif t in ("str", "e"):
                val = v.text
            else:
                val = float(v.text)
            rows.setdefault(ri, {})[col_idx(c.get("r"))] = val
    nrow = max(rows) + 1
    ncol = max(max(d) for d in rows.values()) + 1
    grid = [[rows.get(i, {}).get(j, np.nan) for j in range(ncol)] for i in range(nrow)]
    df = pd.DataFrame(grid[1:], columns=grid[0])
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c])
        except (ValueError, TypeError):
            pass
    return df


def load_table(filename, raw):
    """Baca file unggahan (csv / xlsx / xls) dari bytes."""
    name = filename.lower()
    if name.endswith(".csv"):
        txt = raw.decode("utf-8", errors="ignore")
        sep = ";" if txt.count(";") > txt.count(",") else ","
        return pd.read_csv(io.StringIO(txt), sep=sep)
    return read_xlsx_any(raw)


def is_gallstone(df):
    need = {GALLSTONE_TARGET, "Total Body Water (TBW)", "Lean Mass (LM) (%)", "Muscle Mass (MM)"}
    return need.issubset(df.columns)


# =====================================================================
# 2. PREPROCESSING
# =====================================================================
def vif(X):
    """Variance Inflation Factor dari matriks korelasi."""
    X = X.loc[:, X.std() > 0]
    R = np.corrcoef(X.values, rowvar=False)
    return pd.Series(np.diag(np.linalg.pinv(R)), index=X.columns)


def separation_vars(df, target):
    """Variabel biner yang salah satu kategorinya hanya berisi satu kelas respon."""
    out = []
    for c in df.columns:
        if c != target and df[c].nunique() == 2:
            if (pd.crosstab(df[c], df[target]) == 0).any().any():
                out.append(c)
    return out


C = {
    "W": "Weight", "H": "Height", "BMI": "Body Mass Index (BMI)",
    "TBW": "Total Body Water (TBW)", "ECW": "Extracellular Water (ECW)",
    "ICW": "Intracellular Water (ICW)", "ECF": "Extracellular Fluid/Total Body Water (ECF/TBW)",
    "TBFR": "Total Body Fat Ratio (TBFR) (%)", "LM": "Lean Mass (LM) (%)",
    "TFC": "Total Fat Content (TFC)", "OB": "Obesity (%)", "MM": "Muscle Mass (MM)",
    "TG": "Triglyceride", "HDL": "High Density Lipoprotein (HDL)",
}
DERIVED = {
    C["W"]: "Komponen BMI (BMI = W/H²)",
    C["H"]: "Komponen BMI (BMI = W/H²)",
    C["OB"]: "Turunan BMI (r = 0.92)",
    C["TBW"]: "TBW = ECW + ICW",
    C["ECF"]: "ECF/TBW = 100·ECW/TBW",
    C["LM"]: "LM = 100 − TBFR",
    C["TFC"]: "TFC = Weight × TBFR/100",
    C["MM"]: "Dihitung dari air tubuh + protein (R² = 0.995)",
}


def preprocess_gallstone(df, drop_implausible=True, identity_tol=2.0, drop_derived=True,
                         drop_separation=True, recode_comorbidity=True):
    """Preprocessing khusus dataset Gallstone (sama dengan notebook, Bagian 4)."""
    target = GALLSTONE_TARGET
    d = df.copy()
    rep = {"rows": [], "cols": [], "steps": []}

    # 4.2 nilai tidak masuk akal
    rules = {
        "Obesity (%) > 200": d[C["OB"]] > 200,
        "Muscle Mass < 10 kg": d[C["MM"]] < 10,
        "Triglyceride < 10 mg/dL": d[C["TG"]] < 10,
        "HDL > 150 mg/dL": d[C["HDL"]] > 150,
    }
    implausible = [{"Baris Excel": i + 2, "Aturan": k} for k, m in rules.items() for i in d.index[m]]
    rep["implausible"] = pd.DataFrame(implausible, columns=["Baris Excel", "Aturan"])
    if drop_implausible:
        idx = sorted({r["Baris Excel"] - 2 for r in implausible})
        rep["rows"] += [(i, "Nilai tidak masuk akal") for i in idx]
        d = d.drop(index=idx)
    rep["steps"].append(("Nilai tidak masuk akal", len(df), len(d)))

    # 4.3 konsistensi rumus
    sel = pd.DataFrame({
        "TBW = ECW + ICW": d[C["TBW"]] - (d[C["ECW"]] + d[C["ICW"]]),
        "LM = 100 − TBFR": d[C["LM"]] - (100 - d[C["TBFR"]]),
        "BMI = W/H²": d[C["BMI"]] - d[C["W"]] / (d[C["H"]] / 100) ** 2,
        "ECF/TBW": d[C["ECF"]] - 100 * d[C["ECW"]] / d[C["TBW"]],
        "TFC = W×TBFR/100": d[C["TFC"]] - d[C["W"]] * d[C["TBFR"]] / 100,
    }).abs()
    rep["identity_median"] = sel.median()
    n0 = len(d)
    if identity_tol is not None:
        bad = sel.gt(identity_tol).any(axis=1)
        t = sel[bad].round(2)
        t.insert(0, "Baris Excel", t.index + 2)
        rep["identity"] = t
        rep["rows"] += [(i, "Melanggar rumus") for i in d.index[bad]]
        d = d.loc[~bad]
    else:
        rep["identity"] = pd.DataFrame()
    rep["steps"].append(("Konsistensi rumus", n0, len(d)))

    # 4.4 variabel turunan
    if drop_derived:
        d = d.drop(columns=list(DERIVED))
        rep["cols"] += [(c, r) for c, r in DERIVED.items()]

    # 4.5 separasi & recode
    rep["separation_before"] = separation_vars(d, target)
    if drop_separation:
        for c in rep["separation_before"]:
            d = d.drop(columns=c)
            rep["cols"].append((c, "Separasi (satu kategori hanya berisi satu kelas)"))
    if recode_comorbidity and "Comorbidity" in d:
        rep["comorbidity_before"] = d["Comorbidity"].value_counts().sort_index().to_dict()
        d["Comorbidity"] = (d["Comorbidity"] > 0).astype(int)
    rep["separation_after"] = separation_vars(d, target)

    d[target] = d[target].astype(int)
    rep["vif_before"] = vif(df.drop(columns=target))
    rep["vif_after"] = vif(d.drop(columns=target))
    return d, rep


def preprocess_generic(df, target, positive=None, drop_separation=True, onehot_max=10):
    """Preprocessing umum untuk data unggahan: target biner, NA, kategorik, konstan, separasi."""
    rep = {"rows": [], "cols": [], "steps": [], "implausible": pd.DataFrame(),
           "identity": pd.DataFrame()}
    d = df.copy()
    d.columns = [str(c).strip() for c in d.columns]
    y = d[target]
    levels = sorted(y.dropna().unique(), key=str)
    if len(levels) != 2:
        raise ValueError(f"Variabel respon '{target}' harus biner (2 kategori). Ditemukan {len(levels)}.")
    pos = levels[1] if positive is None else positive
    d[target] = np.where(y.isna(), np.nan, (y == pos).astype(float))

    n0 = len(d)
    na_rows = d.index[d.isna().any(axis=1)]
    rep["rows"] += [(i, "Missing value") for i in na_rows]
    d = d.dropna()
    rep["steps"].append(("Hapus baris missing", n0, len(d)))

    for c in [c for c in d.columns if c != target]:
        if not pd.api.types.is_numeric_dtype(d[c]):
            if d[c].nunique() <= onehot_max:
                dum = pd.get_dummies(d[c], prefix=c, drop_first=True, dtype=int)
                d = pd.concat([d.drop(columns=c), dum], axis=1)
                rep["cols"].append((c, f"Diubah menjadi {dum.shape[1]} dummy"))
            else:
                d = d.drop(columns=c)
                rep["cols"].append((c, "Teks/ID (bukan numerik)"))
    const = [c for c in d.columns if c != target and d[c].nunique() <= 1]
    d = d.drop(columns=const)
    rep["cols"] += [(c, "Konstan") for c in const]

    rep["separation_before"] = separation_vars(d, target)
    if drop_separation:
        d = d.drop(columns=rep["separation_before"])
        rep["cols"] += [(c, "Separasi") for c in rep["separation_before"]]
    rep["separation_after"] = separation_vars(d, target)
    d[target] = d[target].astype(int)
    num = d.drop(columns=target)
    rep["vif_before"] = vif(num)
    rep["vif_after"] = rep["vif_before"]
    rep["positive"] = pos
    return d, rep


def univariate_table(d, target):
    """Statistik per kelas + uji beda (Mann-Whitney / Chi-square)."""
    rows = []
    for c in d.columns:
        if c == target:
            continue
        a, b = d.loc[d[target] == 0, c], d.loc[d[target] == 1, c]
        if d[c].nunique() <= 2:
            ct = pd.crosstab(d[c], d[target])
            p = stats.chi2_contingency(ct)[1] if ct.shape == (2, 2) else np.nan
            uji = "Chi-square"
        else:
            p = stats.mannwhitneyu(a, b).pvalue
            uji = "Mann-Whitney"
        rows.append({"Variabel": c, "Rata-rata (0)": a.mean(), "Rata-rata (1)": b.mean(),
                     "Selisih": b.mean() - a.mean(), "Uji": uji, "p-value": p})
    t = pd.DataFrame(rows).set_index("Variabel")
    t["Signifikan"] = np.where(t["p-value"] < 0.05, "Ya", "Tidak")
    return t


# =====================================================================
# 3. EVALUATOR & FUNGSI FITNESS (sama dengan notebook, Bagian 3 dan 4)
# =====================================================================
FITNESS_INFO = {
    "F1: AUC": "CV-AUC − λ·k/p",
    "F2: ACC": "CV-Accuracy − λ·k/p",
    "F3: AIC": "−AIC / n",
}

# Nilai baku parameter, sama dengan GA_PARAMS, SA_PARAMS, HY_GA_PARAMS, HY_SA_PARAMS di notebook
GA_DEFAULT = dict(pop_size=40, n_gen=60, pc=0.8, pm=None, tour_k=3, stagnation=15, init_prob=0.4)
SA_DEFAULT = dict(T0=0.05, alpha=0.95, T_min=1e-4, iter_per_T=15, n_flips=1, init_prob=0.4)
HY_GA_DEFAULT = dict(pop_size=30, n_gen=40, pc=0.8, pm=None, tour_k=3, stagnation=12, init_prob=0.4)
HY_SA_DEFAULT = dict(T0=0.01, alpha=0.93, T_min=1e-4, iter_per_T=15, n_flips=1)
LAMBDA_DEFAULT = 0.1
TEST_SIZE_DEFAULT = 0.30
SEED_DEFAULT = 42


def make_lr(max_iter=5000):
    """Regresi logistik tanpa regularisasi (penalty=None di notebook).
    scikit-learn >= 1.8 menulisnya sebagai C=np.inf; hasilnya identik."""
    if _SK_VER >= (1, 8):
        return LogisticRegression(C=np.inf, solver="lbfgs", max_iter=max_iter)
    return LogisticRegression(penalty=None, solver="lbfgs", max_iter=max_iter)


class Evaluator:
    """Data latih/uji (70:30 terstratifikasi, StandardScaler di-fit pada data latih) dan fitness dengan cache.

    Fitness F1 identik dengan fitness_auc() di notebook:
    rata-rata AUC StratifiedKFold(5, shuffle=True, random_state=42) dikurangi (λ/p)·k; k = 0 diberi fitness 0.
    """

    def __init__(self, data, target, test_size=TEST_SIZE_DEFAULT, seed=SEED_DEFAULT, folds=5):
        X = data.drop(columns=target)
        y = data[target].astype(int)
        self.target = target
        self.features = X.columns.to_list()
        self.P = len(self.features)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed)
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train.values, y_test.values
        self.scaler = StandardScaler().fit(self.X_train)
        self.Xtr = pd.DataFrame(self.scaler.transform(self.X_train), columns=self.features,
                                index=self.X_train.index)
        self.Xte = pd.DataFrame(self.scaler.transform(self.X_test), columns=self.features,
                                index=self.X_test.index)
        self._Xtr_np = self.Xtr.values
        self.cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        self._cv, self._ll = {}, {}
        self.n_evals = 0

    def selected(self, mask):
        return [self.features[i] for i in np.flatnonzero(mask)]

    def cv_scores(self, mask):
        """(CV-AUC, CV-akurasi) tanpa penalti untuk satu kromosom."""
        key = np.asarray(mask, dtype=int).tobytes()
        if key not in self._cv:
            self.n_evals += 1
            idx = np.flatnonzero(mask)
            r = cross_validate(make_lr(), self._Xtr_np[:, idx], self.y_train,
                               cv=self.cv, scoring=["roc_auc", "accuracy"])
            self._cv[key] = (float(r["test_roc_auc"].mean()), float(r["test_accuracy"].mean()))
        return self._cv[key]

    def loglik(self, mask):
        key = np.asarray(mask, dtype=int).tobytes()
        if key not in self._ll:
            self.n_evals += 1
            idx = np.flatnonzero(mask)
            m = make_lr().fit(self._Xtr_np[:, idx], self.y_train)
            p = np.clip(m.predict_proba(self._Xtr_np[:, idx])[:, 1], 1e-12, 1 - 1e-12)
            self._ll[key] = np.sum(self.y_train * np.log(p) + (1 - self.y_train) * np.log(1 - p))
        return self._ll[key]

    def make_fitness(self, ftype="F1: AUC", lam=LAMBDA_DEFAULT):
        P, n = self.P, len(self.y_train)
        penalty = lam / P            # sama dengan PENALTY = LAMBDA / P di notebook

        def f(mask):
            mask = np.asarray(mask, dtype=int)
            k = int(mask.sum())
            if k == 0:
                return 0.0
            if ftype == "F1: AUC":
                return float(self.cv_scores(mask)[0] - penalty * k)
            if ftype == "F2: ACC":
                return float(self.cv_scores(mask)[1] - penalty * k)
            if ftype == "F3: AIC":
                return float((2 * self.loglik(mask) - 2 * (k + 1)) / n)
            raise ValueError(ftype)
        return f


# =====================================================================
# 4. ALGORITMA (logika dan urutan bilangan acak sama dengan kelas di notebook;
#    callback hanya membaca keadaan, tidak memakai bilangan acak)
# =====================================================================
def run_ga(fit_fn, P, pop_size=40, n_gen=60, pc=0.8, pm=None, tour_k=3, stagnation=15,
           init_prob=0.4, seed=42, callback=None, iter_offset=0, total=None):
    """GeneticAlgorithmFS di notebook: turnamen, uniform crossover, bit-flip, elitisme 1, berhenti bila stagnan."""
    rng = np.random.RandomState(seed)
    pm = 1.0 / P if pm is None else pm
    total = n_gen if total is None else total

    pop = rng.rand(pop_size, P) < init_prob
    for i in range(pop_size):
        if pop[i].sum() == 0:
            pop[i, rng.randint(0, P)] = True
    pop = pop.astype(int)

    def tournament(fit):
        idx = rng.choice(len(pop), tour_k, replace=False)
        return pop[idx[np.argmax(fit[idx])]].copy()

    def crossover(p1, p2):
        if rng.rand() > pc:
            return p1.copy(), p2.copy()
        m = rng.rand(P) < 0.5
        return np.where(m, p1, p2), np.where(m, p2, p1)

    def mutate(ch):
        m = rng.rand(P) < pm
        ch = ch.copy()
        ch[m] = 1 - ch[m]
        if ch.sum() == 0:
            ch[rng.randint(0, P)] = 1
        return ch

    fitness = np.array([fit_fn(ind) for ind in pop])
    best_fit = fitness.max()
    best = pop[fitness.argmax()].copy()
    hist, no_improve = [], 0
    for gen in range(n_gen):
        new_pop = [best.copy()]                       # elitisme
        while len(new_pop) < pop_size:
            c1, c2 = crossover(tournament(fitness), tournament(fitness))
            new_pop.append(mutate(c1))
            if len(new_pop) < pop_size:
                new_pop.append(mutate(c2))
        pop = np.array(new_pop[:pop_size])
        fitness = np.array([fit_fn(ind) for ind in pop])
        if fitness.max() > best_fit:
            best_fit = fitness.max()
            best = pop[fitness.argmax()].copy()
            no_improve = 0
        else:
            no_improve += 1
        info = {"iter": iter_offset + gen + 1, "phase": "GA", "best": float(fitness.max()),
                "mean": float(fitness.mean()), "worst": float(fitness.min()), "k": int(best.sum()),
                "mask": best.copy(), "pop": pop.copy(), "total": total,
                "stopped": no_improve >= stagnation}
        hist.append(info)
        if callback:
            callback(info)
        if no_improve >= stagnation:
            break
    return best, hist


def sa_stages(T0, alpha, T_min):
    """Banyaknya tingkat suhu yang benar-benar dijalankan (sama dengan loop while T > T_min)."""
    T, n = T0, 0
    while T > T_min:
        T *= alpha
        n += 1
    return n


def run_sa(fit_fn, P, T0=0.05, alpha=0.95, T_min=1e-4, iter_per_T=15, n_flips=1, init_prob=0.4,
           init=None, seed=42, callback=None, iter_offset=0, total=None):
    """SimulatedAnnealingFS di notebook: tetangga = balik n bit acak, kriteria Metropolis, pendinginan geometrik."""
    rng = np.random.RandomState(seed)
    total = iter_offset + sa_stages(T0, alpha, T_min) if total is None else total
    if init is None:
        cur = (rng.rand(P) < init_prob).astype(int)
        if cur.sum() == 0:
            cur[rng.randint(0, P)] = 1
    else:
        cur = np.array(init).astype(int).copy()
    f_cur = fit_fn(cur)
    best, f_best = cur.copy(), f_cur
    T, stage, hist = T0, 0, []
    while T > T_min:
        acc = worse = 0
        for _ in range(iter_per_T):
            cand = cur.copy()
            n_flip = rng.randint(1, n_flips + 1)
            idx = rng.choice(P, n_flip, replace=False)
            cand[idx] = 1 - cand[idx]
            if cand.sum() == 0:
                cand[rng.randint(0, P)] = 1
            f_cand = fit_fn(cand)
            delta = f_cand - f_cur
            if delta > 0 or rng.rand() < np.exp(delta / T):
                acc += 1
                worse += delta < 0
                cur, f_cur = cand, f_cand
                if f_cur > f_best:
                    f_best, best = f_cur, cur.copy()
        stage += 1
        info = {"iter": iter_offset + stage, "phase": "SA", "T": T, "current": float(f_cur),
                "best": float(f_best), "mean": float(f_cur), "k": int(best.sum()), "k_cur": int(cur.sum()),
                "mask": best.copy(), "cur_mask": cur.copy(), "accept": acc / iter_per_T,
                "accept_worse": worse / iter_per_T, "total": total}
        hist.append(info)
        if callback:
            callback(info)
        T *= alpha
    return best, hist


def run_hybrid(fit_fn, P, ga=None, sa=None, seed=42, callback=None):
    """Hybrid sekuensial GA → SA (run_hybrid di notebook): SA bersuhu rendah mulai dari solusi terbaik GA,
    dengan seed + 1 untuk fase SA."""
    ga = {**HY_GA_DEFAULT, **(ga or {})}
    sa = {**HY_SA_DEFAULT, **(sa or {})}
    sa.pop("init_prob", None)
    total = ga["n_gen"] + sa_stages(sa["T0"], sa["alpha"], sa["T_min"])
    g_best, g_hist = run_ga(fit_fn, P, seed=seed, callback=callback, total=total, **ga)
    last_pop = g_hist[-1]["pop"] if g_hist else None

    def cb_sa(info):
        info["pop"] = last_pop
        if callback:
            callback(info)
    n_ga = len(g_hist)
    best, s_hist = run_sa(fit_fn, P, init=g_best, seed=seed + 1, callback=cb_sa,
                          iter_offset=n_ga, total=n_ga + sa_stages(sa["T0"], sa["alpha"], sa["T_min"]), **sa)
    return best, g_hist + s_hist


# =====================================================================
# 5. EVALUASI & UJI WALD
# =====================================================================
def wald_table(Xdf, y):
    """Estimasi MLE + uji Wald, OR, CI, uji G, R² McFadden, AIC, BIC (skala asli)."""
    model = make_lr(20000).fit(Xdf, y)
    Xd = np.column_stack([np.ones(len(Xdf)), Xdf.values])
    beta = np.r_[model.intercept_, model.coef_.ravel()]
    pi = 1 / (1 + np.exp(-Xd @ beta))
    cov = np.linalg.pinv(Xd.T @ (Xd * (pi * (1 - pi))[:, None]))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = beta / se
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    tab = pd.DataFrame({"Koefisien": beta, "SE": se, "Wald (z)": z, "p-value": p,
                        "Odds Ratio": np.exp(beta), "OR 2.5%": np.exp(beta - 1.96 * se),
                        "OR 97.5%": np.exp(beta + 1.96 * se)},
                       index=["Intercept"] + list(Xdf.columns))
    sep = ~np.isfinite(se) | (se < 1e-6) | (np.abs(beta) > 15) | (se > 100)
    sep[0] = ~np.isfinite(se[0])
    tab.loc[sep, ["SE", "Wald (z)", "p-value", "OR 2.5%", "OR 97.5%"]] = np.nan
    tab["Signifikan"] = np.where(sep, "Separasi", np.where(tab["p-value"] < 0.05, "Ya", "Tidak"))
    eps = 1e-12
    ll1 = np.sum(y * np.log(pi + eps) + (1 - y) * np.log(1 - pi + eps))
    p0 = y.mean()
    ll0 = len(y) * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
    G = -2 * (ll0 - ll1)
    k, n = Xdf.shape[1], len(y)
    info = {"Log-Likelihood": ll1, "G (LR)": G, "df": k, "p-value (G)": 1 - stats.chi2.cdf(G, k),
            "McFadden R²": 1 - ll1 / ll0, "AIC": -2 * ll1 + 2 * (k + 1),
            "BIC": -2 * ll1 + np.log(n) * (k + 1)}
    return tab, info, model


def evaluate(ev, mask):
    cols = ev.selected(mask)
    model = make_lr().fit(ev.Xtr[cols], ev.y_train)
    prob = model.predict_proba(ev.Xte[cols])[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(ev.y_test, pred, labels=[0, 1]).ravel()
    cv_auc, cv_acc = ev.cv_scores(mask)
    tab, info, _ = wald_table(ev.X_train[cols], ev.y_train)
    fpr, tpr, _ = roc_curve(ev.y_test, prob)
    metrics = {
        "Jumlah Variabel": len(cols), "CV-AUC": cv_auc, "CV-Acc": cv_acc,
        "AIC": info["AIC"], "BIC": info["BIC"],
        "Var. Signifikan": int((tab.drop("Intercept")["Signifikan"] == "Ya").sum()),
        "Accuracy": accuracy_score(ev.y_test, pred),
        "Precision": precision_score(ev.y_test, pred, zero_division=0),
        "Recall": recall_score(ev.y_test, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1-Score": f1_score(ev.y_test, pred, zero_division=0),
        "AUC (uji)": roc_auc_score(ev.y_test, prob),
    }
    return {"metrics": metrics, "prob": prob, "pred": pred, "cm": np.array([[tn, fp], [fn, tp]]),
            "roc": (fpr, tpr), "wald": tab, "wald_info": info, "cols": cols}
