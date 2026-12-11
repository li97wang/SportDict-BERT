"""Recompute the results of SportDict-BERT from the saved path outputs.

    python reproduce.py                 all three domains
    python reproduce.py football        one or more of: football tabletennis dragonlion

For each of the 15 runs of a domain (three splits, five folds), every fusion rule is fitted on the
held-out partition and the test fold is scored once. The tables are printed in the order of the paper,
as mean (SD) over the test folds. If the files in data/ contain a column `text`, the ESR path is
recomputed from the comments: the lexicon is estimated from the base list provided with the texts
(lexicon/base_list.csv) on the training partition of each run and applied to its held-out partition and
test fold.
"""
import math
import re
import sys
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

jieba.setLogLevel(60)

ROOT = Path(__file__).resolve().parent
DOMAINS = {"football": "Football", "tabletennis": "Table tennis", "dragonlion": "Dragon & lion dance"}
PATHS = ["p_esr", "p_roberta", "p_topic"]
ESR_COLUMNS = ["es", "temporal_weight", "negation_count", "has_adversative", "adversative_weight"]

# Lexicon estimation thresholds.
MIN_COMMENTS = 10
MIN_LOG_ODDS = 0.4
SCALE = 3
HAS_LETTER = re.compile(r"[一-鿿A-Za-z]")

# Rule weights of the ESR path. Markers are matched as character strings, negation words as tokens.
TEMPORAL = {"开场": 0.7, "开局": 0.7, "上半场": 0.8, "下半场": 0.9, "最后时刻": 1.5, "绝杀": 1.8,
            "加时": 1.6, "点球": 1.7, "补时": 1.5}
INTENSITY = {"非常": 1.5, "特别": 1.4, "极其": 1.8, "有点": 0.7, "略微": 0.6, "稍微": 0.5,
             "超级": 2.0, "巨": 1.9, "太": 1.6}
ADVERSATIVE = {"但是": -0.5, "然而": -0.5, "可惜": -0.8, "不过": -0.3, "终于": 0.8, "果然": 0.6,
               "虽然": -0.2, "尽管": -0.2, "反而": -0.7}
NEGATION = {"不", "没", "无", "非", "别", "未", "莫", "勿", "毋"}
ALPHA, BETA, WINDOW = 0.3, 0.1, 3


# ESR path

def read_initial(path) -> dict:
    """Base list, the values before estimation, as {word: signed intensity}."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    sign = np.where(table["polarity"] == "1", 1.0, -1.0)
    return dict(zip(table["word"], sign * table["intensity"].astype(float)))


def estimate(base: dict, texts, labels) -> dict:
    """Estimate the lexicon from labelled comments.

    Every entry that occurs in at least MIN_COMMENTS comments takes its polarity and intensity from its
    smoothed log-odds relative to the class prior and is removed when the absolute log-odds is below
    MIN_LOG_ODDS; frequent word segments absent from the base list are added under the same rule.
    Entries with fewer occurrences keep their initial values.
    """
    labels = np.asarray(labels).astype(int)
    pos, neg = {}, {}
    for text, label in zip(texts, labels):
        counts = pos if label == 1 else neg
        for word in set(jieba.lcut(str(text))):
            counts[word] = counts.get(word, 0) + 1
    prior = np.log((int((labels == 1).sum()) + 1) / (int((labels == 0).sum()) + 1))

    def log_odds(word):
        p, n = pos.get(word, 0), neg.get(word, 0)
        return p + n, float(np.log((p + 1) / (n + 1)) - prior)

    def value(lo):
        return float(np.sign(lo) * int(np.clip(round(SCALE * abs(lo)), 1, 9)))

    lexicon = {}
    for word, score in base.items():
        if not HAS_LETTER.search(word):
            continue
        n, lo = log_odds(word)
        if n < MIN_COMMENTS:
            lexicon[word] = score
        elif abs(lo) >= MIN_LOG_ODDS:
            lexicon[word] = value(lo)
    for word in set(pos) | set(neg):
        if word in base or len(word) < 2 or not HAS_LETTER.search(word):
            continue
        n, lo = log_odds(word)
        if n >= MIN_COMMENTS and abs(lo) >= MIN_LOG_ODDS:
            lexicon[word] = value(lo)
    return lexicon


def esr_score(text, lexicon: dict) -> dict:
    """The score ES of one comment and the four rule-based inputs of the gating network."""
    text = str(text)
    tokens = jieba.lcut(text)
    base = float(sum([lexicon[t] for t in tokens if t in lexicon]))
    temporal = max([w for m, w in TEMPORAL.items() if m in text], default=1.0)
    intensity = max([w for m, w in INTENSITY.items() if m in text], default=1.0)
    negations = [i for i, token in enumerate(tokens) if token in NEGATION]
    negation = 0.0
    for i in negations:
        negation += min(WINDOW, len(tokens) - i - 1) * ALPHA
    adversatives = [w for m, w in ADVERSATIVE.items() if m in text]
    adversative = float(sum(adversatives))
    es = base * temporal * intensity - negation * abs(base) + adversative
    return dict(es=es, temporal_weight=max(1.0, temporal), negation_count=len(negations),
                has_adversative=int(bool(adversatives)), adversative_weight=adversative)


def with_esr(frame: pd.DataFrame, lexicon: dict) -> pd.DataFrame:
    scores = pd.DataFrame([esr_score(t, lexicon) for t in frame["text"]], index=frame.index)
    return frame.drop(columns=ESR_COLUMNS).join(scores)


def esr_probability(frame: pd.DataFrame) -> pd.DataFrame:
    """Confidence tanh(BETA |ES|), positive-class probability and label of the ESR path."""
    out = frame.copy()
    out["cs_esr"] = [math.tanh(abs(es) * BETA) for es in out["es"]]
    out["p_esr"] = 0.5 + 0.5 * np.sign(out["es"].to_numpy()) * out["cs_esr"].to_numpy()
    out["y_esr"] = (out["p_esr"] >= 0.5).astype(int)
    return out


# Fusion

def gate_features(d: pd.DataFrame) -> np.ndarray:
    """The 18 inputs of the gating network."""
    def col(name):
        return d[name].to_numpy(dtype=float)

    es, cs_esr, cs_roberta = col("es"), col("cs_esr"), col("cs_roberta")
    y_esr, y_roberta, y_topic = (es > 0).astype(float), col("y_roberta"), col("y_topic")
    agree = ((y_esr == y_roberta) & (y_roberta == y_topic)).astype(float)
    x = np.column_stack([
        cs_esr, cs_roberta, es, y_roberta, col("negation_count"), col("has_adversative"),
        col("temporal_weight"), col("topic_confidence"), col("adversative_weight"), col("cs_topic"), y_topic,
        np.abs(cs_roberta - cs_esr), np.abs(es), y_esr, y_roberta, y_topic, agree, y_esr + y_roberta + y_topic,
    ])
    return np.where(np.isnan(x), 0.0, x)


class GatingNetwork:
    """Two hidden layers on the 18 gate inputs, followed by an attention layer whose softmax weights
    combine the three path probabilities (AFS), or, with attention=False, by a sigmoid output that
    predicts the label directly. Both heads are created in every fit, so that the two variants draw
    the same initial weights and dropout masks."""

    HIDDEN, LR, EPOCHS, PATIENCE, SEED, VAL_FRAC = 64, 1e-3, 300, 40, 42, 0.2

    def __init__(self, attention: bool = True):
        self.attention = attention

    def _build(self, n_inputs: int):
        h = self.HIDDEN
        backbone = torch.nn.Sequential(
            torch.nn.Linear(n_inputs, h), torch.nn.GELU(), torch.nn.Dropout(0.2),
            torch.nn.Linear(h, h // 2), torch.nn.GELU(), torch.nn.Dropout(0.1))
        sigmoid_head = torch.nn.Linear(h // 2, 1)
        attention_head = torch.nn.Linear(h // 2, len(PATHS))
        self.layers = (backbone, attention_head if self.attention else sigmoid_head)

    def _forward(self, x, p):
        z = self.layers[1](self.layers[0](x))
        if self.attention:
            w = F.softmax(z, dim=1)
            return (w * p).sum(dim=1).clamp(1e-6, 1 - 1e-6), w
        return torch.sigmoid(z.squeeze(1)).clamp(1e-6, 1 - 1e-6), torch.zeros((x.shape[0], len(PATHS)))

    def _mode(self, train: bool):
        for m in self.layers:
            m.train(train)

    def fit(self, d: pd.DataFrame, y):
        torch.manual_seed(self.SEED)
        np.random.seed(self.SEED)
        y = np.asarray(y).astype(int)
        x = gate_features(d)
        stratify = y if np.bincount(y, minlength=2).min() >= 2 else None
        tr, va = train_test_split(np.arange(len(y)), test_size=self.VAL_FRAC, random_state=self.SEED, stratify=stratify)
        self.scaler = MinMaxScaler().fit(x[tr])
        xt = torch.tensor(self.scaler.transform(x), dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        p = torch.tensor(d[PATHS].to_numpy(dtype=np.float32))
        self._build(x.shape[1])
        params = [q for m in self.layers for q in m.parameters()]
        opt = torch.optim.AdamW(params, lr=self.LR, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.EPOCHS, eta_min=1e-5)
        best, best_state, wait = float("inf"), None, 0
        for _ in range(self.EPOCHS):
            self._mode(True)
            opt.zero_grad()
            pred, _ = self._forward(xt[tr], p[tr])
            F.binary_cross_entropy(pred, yt[tr]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            self._mode(False)
            with torch.no_grad():
                pred, _ = self._forward(xt[va], p[va])
                val_loss = F.binary_cross_entropy(pred, yt[va]).item()
            if val_loss < best - 1e-4:
                best, wait = val_loss, 0
                best_state = [{k: v.clone() for k, v in m.state_dict().items()} for m in self.layers]
            else:
                wait += 1
                if wait >= self.PATIENCE:
                    break
        for m, state in zip(self.layers, best_state):
            m.load_state_dict(state)
        self._mode(False)
        return self

    def predict(self, d: pd.DataFrame):
        """Fused probability and the weights over (ESR, RoBERTa, topic path)."""
        x = torch.tensor(self.scaler.transform(gate_features(d)), dtype=torch.float32)
        with torch.no_grad():
            p, w = self._forward(x, torch.tensor(d[PATHS].to_numpy(dtype=np.float32)))
        return p.numpy().astype(float), w.numpy().astype(float)


def without_path(d: pd.DataFrame, path: str) -> pd.DataFrame:
    """Path ablation: the removed path outputs probability 0.5, label 0 and confidence 0."""
    x = d.copy()
    if path == "esr":
        x["es"], x["cs_esr"], x["p_esr"] = 0.0, 0.0, 0.5
    else:
        x[f"p_{path}"], x[f"y_{path}"], x[f"cs_{path}"] = 0.5, 0, 0.0
    return x


def _logit(d: pd.DataFrame, cols):
    p = np.clip(d[cols].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stacking(heldout: pd.DataFrame, test: pd.DataFrame, cols=PATHS, seed: int = 0) -> np.ndarray:
    """Logistic-regression stacking on path logits; C is chosen by stratified cross-validation
    within the held-out partition."""
    xd, xt = _logit(heldout, cols), _logit(test, cols)
    y = heldout["label"].to_numpy().astype(int)
    k = int(min(5, np.bincount(y, minlength=2).min()))
    best_c = 1.0
    if k >= 2:
        best = -1.0
        for c in (0.01, 0.1, 1, 10, 100):
            scores = []
            for tr, va in StratifiedKFold(k, shuffle=True, random_state=seed).split(xd, y):
                model = LogisticRegression(C=c, max_iter=2000).fit(xd[tr], y[tr])
                scores.append(f1_score(y[va], model.predict(xd[va]), average="macro", zero_division=0))
            if np.mean(scores) > best + 1e-9:
                best, best_c = float(np.mean(scores)), c
    return LogisticRegression(C=best_c, max_iter=2000).fit(xd, y).predict_proba(xt)[:, 1]


def learned_weights(heldout: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """One softmax-constrained weight per path, fitted by cross-entropy on the held-out partition."""
    pd_, pt = heldout[PATHS].to_numpy(dtype=float), test[PATHS].to_numpy(dtype=float)
    y = heldout["label"].to_numpy().astype(int)

    def softmax(t):
        w = np.exp(t - t.max())
        return w / w.sum()

    def nll(t):
        p = np.clip(pd_ @ softmax(t), 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    return pt @ softmax(minimize(nll, np.zeros(len(PATHS)), method="L-BFGS-B").x)


def mean_probability(test: pd.DataFrame) -> np.ndarray:
    return test[PATHS].mean(axis=1).to_numpy()


def majority_vote(test: pd.DataFrame) -> np.ndarray:
    return ((test["y_esr"] + test["y_roberta"] + test["y_topic"]) >= 2).astype(float).to_numpy()


def fixed_weights(test: pd.DataFrame) -> np.ndarray:
    """Confidence-weighted combination of the ESR score and the RoBERTa label with weights 0.3 and 0.5."""
    num = test["es"] * 0.3 * test["cs_esr"] + test["y_roberta"] * 0.5 * test["cs_roberta"]
    total = test["cs_esr"] * 0.3 + test["cs_roberta"] * 0.5
    score = np.where(total > 0, num / total.replace(0, np.nan), num)
    return (np.nan_to_num(score) > 0).astype(float)


def platt_scaled(heldout: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    def logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    model = LogisticRegression(C=1e6, max_iter=1000).fit(logit(heldout["p_roberta"]), heldout["label"].astype(int))
    return model.predict_proba(logit(test["p_roberta"]))[:, 1]


# Evaluation

def ece(y, p, n_bins: int = 15) -> float:
    """Expected calibration error over equal-width bins of the predicted-label confidence."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    conf = np.where(p >= 0.5, p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def metrics(y, p) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    pred = (p >= 0.5).astype(int)
    varied = len(np.unique(pred)) > 1 and len(np.unique(y)) > 1
    return dict(
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
        f1_pos=float(f1_score(y, pred, pos_label=1, zero_division=0)),
        f1_neg=float(f1_score(y, pred, pos_label=0, zero_division=0)),
        balanced_acc=float(balanced_accuracy_score(y, pred)),
        mcc=float(matthews_corrcoef(y, pred)) if varied else 0.0,
        auroc=float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        ece=ece(y, p),
        brier=float(brier_score_loss(y, p)),
    )


def corrected_interval(diffs, rho: float = 0.25) -> dict:
    """Mean paired difference over the J test folds with its Nadeau-Bengio corrected 95% interval;
    the variance of the mean is s^2 (1/J + rho), with rho = n_test / n_train = 1/4 for five folds."""
    d = np.asarray(diffs, dtype=float)
    j = len(d)
    mean = float(d.mean())
    half = stats.t.ppf(0.975, df=j - 1) * float(np.sqrt(d.var(ddof=1) * (1.0 / j + rho)))
    return dict(mean=mean, low=mean - half, high=mean + half, wins=int((d > 0).sum()), n=j)


# Runs

def with_topic_path(d: pd.DataFrame, source: str) -> pd.DataFrame:
    """Fill the topic-path slot with the MacBERT-LDA path, the RoBERTa-LDA path, or MacBERT alone."""
    x = d.copy()
    if source == "roberta_lda":
        x["p_topic"], x["y_topic"], x["cs_topic"] = d["p_roberta_lda"], d["y_roberta_lda"], d["cs_roberta_lda"]
    else:
        p = d[f"p_{source}"].to_numpy(dtype=float)
        x["p_topic"], x["y_topic"], x["cs_topic"] = p, (p >= 0.5).astype(int), np.maximum(p, 1 - p)
    return x


def run_fold(data: pd.DataFrame, paths: pd.DataFrame, base, seed: int, fold: int):
    run = paths[(paths["seed"] == seed) & (paths["fold"] == fold)]
    info = data.set_index("uid")[[c for c in ("text", "label") if c in data]]
    heldout = run[run["split"] == "heldout"].join(info, on="uid").reset_index(drop=True)
    test = run[run["split"] == "test"].join(info, on="uid").reset_index(drop=True)
    if base is not None:
        training = data[(data[f"fold_s{seed}"] != fold) & ~data["uid"].isin(heldout["uid"])]
        lexicon = estimate(base, training["text"], training["label"])
        heldout, test = with_esr(heldout, lexicon), with_esr(test, lexicon)
    heldout, test = esr_probability(heldout), esr_probability(test)
    scaler = MinMaxScaler().fit(heldout[["cs_roberta"]])
    heldout["cs_roberta"] = scaler.transform(heldout[["cs_roberta"]]).ravel()
    test["cs_roberta"] = scaler.transform(test[["cs_roberta"]]).ravel()

    h, t = with_topic_path(heldout, "macbert_lda"), with_topic_path(test, "macbert_lda")
    y_heldout = h["label"].to_numpy().astype(int)
    p = {name: test[f"p_{name}"].to_numpy(dtype=float) for name in ("roberta", "macbert", "macbert_lda", "esr")}
    p["afs"], weights = GatingNetwork().fit(h, y_heldout).predict(t)
    p["stacking"] = stacking(h, t, seed=seed)
    p["learned_weights"] = learned_weights(h, t)
    p["mlp_without_attention"] = GatingNetwork(attention=False).fit(h, y_heldout).predict(t)[0]
    p["mean_probability"] = mean_probability(t)
    p["majority_vote"] = majority_vote(t)
    p["fixed_weights"] = fixed_weights(t)
    for path in ("esr", "topic", "roberta"):
        p[f"afs_without_{path}"] = GatingNetwork().fit(without_path(h, path), y_heldout).predict(without_path(t, path))[0]
    p["afs_shared_encoder"] = GatingNetwork().fit(with_topic_path(heldout, "roberta_lda"), y_heldout).predict(
        with_topic_path(test, "roberta_lda"))[0]
    hm, tm = with_topic_path(heldout, "macbert"), with_topic_path(test, "macbert")
    p["stacking_no_topic_prior"] = stacking(hm, tm, seed=seed)
    p["stacking_two_encoders"] = stacking(hm, tm, cols=["p_roberta", "p_topic"], seed=seed)
    p["roberta_platt"] = platt_scaled(heldout, test)

    y = test["label"].to_numpy().astype(int)
    rows = [dict(seed=seed, fold=fold, model=name, **metrics(y, prob)) for name, prob in p.items()]
    wrong = (p["roberta"] >= 0.5).astype(int) != y
    for name in ("roberta_lda", "macbert", "macbert_lda", "esr"):
        q = test[f"p_{name}"].to_numpy(dtype=float)
        same = (q >= 0.5) == (p["roberta"] >= 0.5)
        right = (q >= 0.5).astype(int) == y
        rows.append(dict(seed=seed, fold=fold, model=f"diversity_{name}", agreement=float(same.mean()),
                         correct_where_roberta_errs=float(right[wrong].mean()), either_correct=float((right | ~wrong).mean())))
    return rows, weights


def domain_runs(domain: str):
    """Per-fold metrics and the AFS weights of the 15 runs of a domain."""
    if not (ROOT / "data" / f"{domain}.csv").exists() or not (ROOT / "path_outputs" / f"{domain}.csv.gz").exists():
        sys.exit("data/ and path_outputs/ are provided by the corresponding author on request (see README.md)")
    data = pd.read_csv(ROOT / "data" / f"{domain}.csv", dtype={"uid": str}, encoding="utf-8-sig")
    paths = pd.read_csv(ROOT / "path_outputs" / f"{domain}.csv.gz", dtype={"uid": str}, converters={"es": float})
    for name in ("roberta", "roberta_lda"):
        paths[f"y_{name}"] = (paths[f"p_{name}"] >= 0.5).astype(int)
    base = None
    if "text" in data:
        if not (ROOT / "lexicon" / "base_list.csv").exists():
            sys.exit("data/ contains comment texts: place the base list provided with them at lexicon/base_list.csv")
        base = read_initial(ROOT / "lexicon" / "base_list.csv")
    rows, weights = [], []
    for seed, fold in sorted(set(zip(paths["seed"], paths["fold"]))):
        r, w = run_fold(data, paths, base, int(seed), int(fold))
        rows += r
        weights.append(w)
        print(f"{domain} split {seed} fold {fold} done", file=sys.stderr, flush=True)
    return pd.DataFrame(rows), np.vstack(weights)


# Tables

def cell(values) -> str:
    return f"{100 * np.mean(values):.2f} ({100 * np.std(values, ddof=1):.2f})"


def delta(a, b) -> str:
    r = corrected_interval(np.asarray(a) - np.asarray(b))
    return f"{100 * r['mean']:+.2f} [{100 * r['low']:+.2f}, {100 * r['high']:+.2f}]  {r['wins']}/{r['n']}"


def show(title: str, header: list, rows: list):
    print(title)
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    for r in [header] + rows:
        print("  " + "  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
    print()


def report(name: str, m: pd.DataFrame, weights: np.ndarray):
    f1 = m.pivot_table(index=["seed", "fold"], columns="model", values="macro_f1")

    def metric(model, column):
        return m.loc[m["model"] == model, column].to_numpy()

    print(f"==== {name}: {len(f1)} test folds ====\n")
    rows = [("RoBERTa-wwm-ext", "roberta"), ("MacBERT", "macbert"), ("MacBERT-LDA path", "macbert_lda"),
            ("ESR path", "esr"), ("SportDict-BERT (three paths + AFS)", "afs")]
    show("Model comparison: macro-F1, difference from RoBERTa-wwm-ext [95% CI], wins",
         ["Model", "Macro-F1", "Difference"],
         [[label, cell(f1[k]), "" if k == "roberta" else delta(f1[k], f1["roberta"])] for label, k in rows])

    rows = [("RoBERTa-wwm-ext", "roberta"), ("MacBERT", "macbert"), ("ESR path", "esr"), ("SportDict-BERT", "afs")]
    columns = ["f1_pos", "f1_neg", "balanced_acc", "mcc", "auroc"]
    show("Per-class and threshold-free metrics", ["Model", "F1+", "F1-", "BA", "MCC", "AUROC"],
         [[label] + [cell(metric(k, c)) for c in columns] for label, k in rows])

    rows = [("AFS (attention-weighted mixture)", "afs"), ("Logistic-regression stacking", "stacking"),
            ("Learned scalar weights", "learned_weights"), ("MLP without attention head", "mlp_without_attention"),
            ("Mean-probability fusion", "mean_probability"),
            ("Majority voting", "majority_vote"), ("Fixed-weight fusion", "fixed_weights")]
    show("Fusion strategies: macro-F1, difference from stacking, difference from RoBERTa-wwm-ext",
         ["Fusion strategy", "Macro-F1", "vs. stacking", "vs. RoBERTa"],
         [[label, cell(f1[k]), "" if k == "stacking" else delta(f1[k], f1["stacking"]), delta(f1[k], f1["roberta"])]
          for label, k in rows])

    rows = [("Full model: MacBERT-LDA + RoBERTa + ESR (AFS)", "afs"), ("w/o ESR path (AFS)", "afs_without_esr"),
            ("w/o MacBERT-LDA path (AFS)", "afs_without_topic"), ("w/o RoBERTa path (AFS)", "afs_without_roberta"),
            ("RoBERTa-LDA in place of MacBERT-LDA (AFS)", "afs_shared_encoder"),
            ("MacBERT in place of MacBERT-LDA (stacking)", "stacking_no_topic_prior"),
            ("RoBERTa + MacBERT only (stacking)", "stacking_two_encoders")]
    show("Path ablation and architecture variants: macro-F1, difference from RoBERTa-wwm-ext",
         ["Configuration", "Macro-F1", "Difference"],
         [[label, cell(f1[k]), delta(f1[k], f1["roberta"])] for label, k in rows])

    rows = [("RoBERTa-LDA (shared encoder)", "roberta_lda"), ("MacBERT", "macbert"), ("MacBERT-LDA", "macbert_lda"), ("ESR", "esr")]
    columns = ["agreement", "correct_where_roberta_errs", "either_correct"]
    show("Diversity with respect to the RoBERTa path (%)", ["Path", "Agreement", "Correct where RoBERTa errs", "Either correct"],
         [[label] + [f"{100 * metric(f'diversity_{k}', c).mean():.1f}" for c in columns] for label, k in rows])

    rows = [("RoBERTa-wwm-ext, raw probabilities", "roberta"), ("RoBERTa-wwm-ext, Platt-scaled", "roberta_platt"),
            ("Logistic-regression stacking", "stacking"), ("SportDict-BERT (AFS)", "afs")]
    show("Probability quality (x100)", ["Model", "ECE", "Brier"],
         [[label, cell(metric(k, "ece")), cell(metric(k, "brier"))] for label, k in rows])

    largest = weights.argmax(axis=1)
    show("AFS weights over the three paths (test folds pooled)", ["Path", "Mean", "Median", "P10", "P90", "Share (%)"],
         [[label, f"{w.mean():.3f}", f"{np.median(w):.3f}", f"{np.quantile(w, 0.1):.3f}", f"{np.quantile(w, 0.9):.3f}",
           f"{100 * (largest == i).mean():.1f}"]
          for i, (label, w) in enumerate(zip(("ESR", "RoBERTa", "MacBERT-LDA"), weights.T))])


if __name__ == "__main__":
    for domain in sys.argv[1:] or list(DOMAINS):
        report(DOMAINS[domain], *domain_runs(domain))
