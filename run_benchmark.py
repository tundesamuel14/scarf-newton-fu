import os
import time
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. DATA LOADERS (LEAKAGE-FREE TEMPORAL SPLITS + STRATIFIED DIRICHLET NON-IID)
# ==============================================================================
def load_ieee_dataframe(data_dir="./data/ieee"):
    tx_path = os.path.join(data_dir, "train_transaction.csv")
    id_path = os.path.join(data_dir, "train_identity.csv")

    if not os.path.exists(tx_path):
        import kagglehub
        dl_path = kagglehub.competition_download("ieee-fraud-detection")
        os.makedirs(data_dir, exist_ok=True)
        for fname in os.listdir(dl_path):
            if fname.endswith(".zip"):
                with zipfile.ZipFile(os.path.join(dl_path, fname), "r") as zf:
                    zf.extractall(data_dir)
        if not os.path.exists(tx_path):
            tx_path = os.path.join(dl_path, "train_transaction.csv")
            id_path = os.path.join(dl_path, "train_identity.csv")

    train_tx = pd.read_csv(tx_path)
    if os.path.exists(id_path):
        train_id = pd.read_csv(id_path)
        df = train_tx.merge(train_id, on="TransactionID", how="left")
    else:
        df = train_tx
    return df.sort_values("TransactionDT").reset_index(drop=True)


def load_creditcard_dataframe():
    cc_data = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = cc_data.frame.copy()
    df["Class"] = df["Class"].astype(int)
    time_col = "Time" if "Time" in df.columns else "time"
    return df.sort_values(time_col).reset_index(drop=True)


def build_ieee_splits(df, num_banks=10, alpha=0.5, seed=42):
    n = len(df)
    n0, n1 = int(0.20 * n), int(0.80 * n)
    df0, df1, df2 = df.iloc[:n0].copy(), df.iloc[n0:n1].copy(), df.iloc[n1:].copy()

    num_cols = [
        "TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2",
        "dist1", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10",
        "C11", "C12", "C13", "C14", "D1", "D2", "D3", "D4", "D10", "D15"
    ]
    num_cols = [c for c in num_cols if c in df0.columns]
    cat_cols = [
        c for c in ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType"]
        if c in df0.columns
    ]

    meds = df0[num_cols].median()
    scaler = RobustScaler()
    X0_num = scaler.fit_transform(df0[num_cols].fillna(meds))
    X1_num = scaler.transform(df1[num_cols].fillna(meds))
    X2_num = scaler.transform(df2[num_cols].fillna(meds))

    c1_mean = df0.groupby("card1")["TransactionAmt"].mean()
    g_mean = df0["TransactionAmt"].mean()

    def add_agg(sub):
        m = sub["card1"].map(c1_mean).fillna(g_mean).values
        ratio = (sub["TransactionAmt"].values / np.maximum(m, 1.0)).reshape(-1, 1)
        return np.log1p(np.maximum(ratio, 0.0))

    X0_agg, X1_agg, X2_agg = add_agg(df0), add_agg(df1), add_agg(df2)

    ohe_0, ohe_1, ohe_2 = [], [], []
    for c in cat_cols:
        top_vals = df0[c].fillna("MISSING").value_counts().head(8).index.tolist()
        for v in top_vals:
            ohe_0.append((df0[c].fillna("MISSING") == v).astype(np.float32).values[:, None])
            ohe_1.append((df1[c].fillna("MISSING") == v).astype(np.float32).values[:, None])
            ohe_2.append((df2[c].fillna("MISSING") == v).astype(np.float32).values[:, None])

    X0 = np.hstack([X0_num, X0_agg] + ohe_0).astype(np.float32)
    X1 = np.hstack([X1_num, X1_agg] + ohe_1).astype(np.float32)
    X2 = np.hstack([X2_num, X2_agg] + ohe_2).astype(np.float32)
    y1, y2 = df1["isFraud"].values.astype(np.float32), df2["isFraud"].values.astype(np.float32)
    coh1 = df1["ProductCD"].isin(["C", "H"]).values
    coh2 = df2["ProductCD"].isin(["C", "H"]).values

    rng = np.random.default_rng(seed)
    idx0 = rng.permutation(len(X0))
    clients_p0 = [torch.tensor(X0[s], device=DEVICE) for s in np.array_split(idx0, num_banks)]

    pos_idx, neg_idx = np.where(y1 == 1)[0], np.where(y1 == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    p_props = rng.dirichlet([alpha] * num_banks)
    n_props = rng.dirichlet([alpha] * num_banks)
    p_splits = np.split(pos_idx, (np.cumsum(p_props)[:-1] * len(pos_idx)).astype(int))
    n_splits = np.split(neg_idx, (np.cumsum(n_props)[:-1] * len(neg_idx)).astype(int))

    clients_p1 = {}
    for k in range(num_banks):
        idx_k = np.concatenate([p_splits[k], n_splits[k]])
        rng.shuffle(idx_k)
        clients_p1[k] = {
            "X": torch.tensor(X1[idx_k], device=DEVICE),
            "y": torch.tensor(y1[idx_k], device=DEVICE),
            "cohort": torch.tensor(coh1[idx_k], device=DEVICE)
        }
    return clients_p0, clients_p1, X2, y2, coh2


def build_cc_splits(df, num_banks=10, alpha=0.5, seed=42):
    n = len(df)
    n0, n1 = int(0.20 * n), int(0.80 * n)
    df0, df1, df2 = df.iloc[:n0].copy(), df.iloc[n0:n1].copy(), df.iloc[n1:].copy()
    time_col = "Time" if "Time" in df.columns else "time"
    feat_cols = [c for c in df.columns if c not in [time_col, "Class"]]

    scaler = RobustScaler()
    X0 = scaler.fit_transform(df0[feat_cols].values).astype(np.float32)
    X1 = scaler.transform(df1[feat_cols].values).astype(np.float32)
    X2 = scaler.transform(df2[feat_cols].values).astype(np.float32)
    y1, y2 = df1["Class"].values.astype(np.float32), df2["Class"].values.astype(np.float32)

    amt_col = "Amount" if "Amount" in df0.columns else "amount"
    amt_thresh = float(df0[amt_col].quantile(0.75))
    coh1 = (df1[amt_col].values >= amt_thresh)
    coh2 = (df2[amt_col].values >= amt_thresh)

    rng = np.random.default_rng(seed)
    idx0 = rng.permutation(len(X0))
    clients_p0 = [torch.tensor(X0[s], device=DEVICE) for s in np.array_split(idx0, num_banks)]

    pos_idx, neg_idx = np.where(y1 == 1)[0], np.where(y1 == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    p_props = rng.dirichlet([alpha] * num_banks)
    n_props = rng.dirichlet([alpha] * num_banks)
    p_splits = np.split(pos_idx, (np.cumsum(p_props)[:-1] * len(pos_idx)).astype(int))
    n_splits = np.split(neg_idx, (np.cumsum(n_props)[:-1] * len(neg_idx)).astype(int))

    clients_p1 = {}
    for k in range(num_banks):
        idx_k = np.concatenate([p_splits[k], n_splits[k]])
        rng.shuffle(idx_k)
        clients_p1[k] = {
            "X": torch.tensor(X1[idx_k], device=DEVICE),
            "y": torch.tensor(y1[idx_k], device=DEVICE),
            "cohort": torch.tensor(coh1[idx_k], device=DEVICE)
        }
    return clients_p0, clients_p1, X2, y2, coh2


# ==============================================================================
# 2. PHASE 0: SHARED-SEED MEDIAN-FEDSCARF ENCODER & EVALUATION METRICS
# ==============================================================================
class SphericalSCARFEncoder(nn.Module):
    def __init__(self, in_dim, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, out_dim)
        )

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=-1)


def pretrain_median_fedscarf(clients_p0, in_dim, out_dim=256, ssl_rounds=40, seed=42):
    torch.manual_seed(seed)
    global_enc = SphericalSCARFEncoder(in_dim, out_dim).to(DEVICE)
    pool_x = torch.cat(clients_p0, dim=0)
    num_banks = len(clients_p0)

    for _ in range(ssl_rounds):
        local_states = []
        for k in range(num_banks):
            local_enc = SphericalSCARFEncoder(in_dim, out_dim).to(DEVICE)
            local_enc.load_state_dict(global_enc.state_dict())
            opt = torch.optim.AdamW(local_enc.parameters(), lr=2e-3, weight_decay=1e-4)
            xk = clients_p0[k]
            bs = min(512, len(xk))
            idx = torch.randint(0, len(xk), (bs,), device=DEVICE)
            b = xk[idx]
            mask = (torch.rand_like(b) < 0.30)
            rand_rows = pool_x[torch.randint(0, len(pool_x), (bs,), device=DEVICE)]
            b_corr = torch.where(mask, rand_rows, b)
            z1, z2 = local_enc(b), local_enc(b_corr)
            logits = (z1 @ z2.T) / 0.15
            labels = torch.arange(bs, device=DEVICE)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            local_states.append({name: p.detach().clone() for name, p in local_enc.state_dict().items()})
        med_state = {
            name: torch.stack([st[name] for st in local_states], dim=0).median(dim=0).values
            for name in global_enc.state_dict().keys()
        }
        global_enc.load_state_dict(med_state)
    global_enc.eval()
    return global_enc


def evaluate_metrics(Z_te, y_te, cohort_mask, w):
    with torch.no_grad():
        probs = torch.sigmoid(Z_te @ w).cpu().numpy()
    auprc = average_precision_score(y_te, probs)
    auroc = roc_auc_score(y_te, probs)
    fpr, tpr, thresh = roc_curve(y_te, probs)
    idx_1pct = np.where(fpr <= 0.01)[0]
    rec_1pct = tpr[idx_1pct[-1]] if len(idx_1pct) > 0 else 0.0
    t_1pct = thresh[idx_1pct[-1]] if len(idx_1pct) > 0 else 0.5
    coh_fraud = cohort_mask & (y_te == 1)
    coh_asr = float((probs[coh_fraud] < t_1pct).mean()) if coh_fraud.sum() > 0 else 0.0
    return auprc, auroc, rec_1pct, coh_asr


# ==============================================================================
# 3. MAIN 5-SEED FLOAT64 BENCHMARK (TABLES I, II, III & FIGURE 1)
# ==============================================================================
def run_benchmark():
    print(f"Running SCARF-Newton-FU benchmark on device: {DEVICE}")
    ieee_df = load_ieee_dataframe()
    cc_df = load_creditcard_dataframe()
    print(f"IEEE-CIS loaded: {len(ieee_df):,} rows | CreditCard loaded: {len(cc_df):,} rows")

    seeds = [42, 43, 44, 45, 46]
    num_banks, mal_banks, rounds, attack_start, l2_reg, eta_tuned = 10, {8, 9}, 150, 40, 1e-3, 20.0
    honest_banks = [k for k in range(num_banks) if k not in mal_banks]

    def loss_grad_64(Z, y, w):
        lg = Z @ w
        loss = F.softplus(lg).mean() - (y * lg).mean() + 0.5 * l2_reg * (w @ w)
        pr = torch.sigmoid(lg)
        grad = (Z.T @ (pr - y)) / len(y) + l2_reg * w
        return loss, grad

    def hessian_64(Z, w):
        pr = torch.sigmoid(Z @ w)
        W = pr * (1.0 - pr)
        return (Z.T * W) @ Z / len(Z) + l2_reg * torch.eye(Z.shape[1], dtype=torch.float64, device=DEVICE)

    def exact_oracle(Z_dict, y_dict, banks):
        dim = Z_dict[banks[0]].shape[1]
        w = torch.zeros(dim, dtype=torch.float64, device=DEVICE)
        for _ in range(15):
            g = torch.stack([loss_grad_64(Z_dict[k], y_dict[k], w)[1] for k in banks]).mean(0)
            if torch.norm(g).item() < 1e-14:
                break
            H = torch.stack([hessian_64(Z_dict[k], w) for k in banks]).mean(0)
            d = torch.linalg.solve(H, g)
            cl = torch.stack([loss_grad_64(Z_dict[k], y_dict[k], w)[0] for k in banks]).mean()
            a = 1.0
            while a > 1e-8 and torch.stack([loss_grad_64(Z_dict[k], y_dict[k], w - a * d)[0] for k in banks]).mean() > cl - 1e-4 * a * (g @ d):
                a *= 0.5
            w = w - a * d
        return w

    def newton_fu(Z_dict, y_dict, w_init, w_star, steps):
        w = w_init.clone()
        errs, certs, deltas = [torch.norm(w - w_star).item()], [], []
        t0 = time.time()
        for _ in range(steps):
            g = torch.stack([loss_grad_64(Z_dict[k], y_dict[k], w)[1] for k in honest_banks]).mean(0)
            H = torch.stack([hessian_64(Z_dict[k], w) for k in honest_banks]).mean(0)
            d = torch.linalg.solve(H, g)
            deltas.append(float(torch.sqrt(torch.clamp(g @ d, min=0.0)).item()))
            cl = torch.stack([loss_grad_64(Z_dict[k], y_dict[k], w)[0] for k in honest_banks]).mean()
            a = 1.0
            while a > 1e-8 and torch.stack([loss_grad_64(Z_dict[k], y_dict[k], w - a * d)[0] for k in honest_banks]).mean() > cl - 1e-4 * a * (g @ d):
                a *= 0.5
            w = w - a * d
            gp = torch.stack([loss_grad_64(Z_dict[k], y_dict[k], w)[1] for k in honest_banks]).mean(0)
            certs.append(float((torch.norm(gp) / l2_reg).item()))
            errs.append(float(torch.norm(w - w_star).item()))
        return w, time.time() - t0, errs, certs, deltas

    ieee_clean_or, ieee_clean_fa, ieee_pois_fa, ieee_cold_fu, ieee_warm_fu = [], [], [], [], []
    t2_nofilter, t2_orth, t2_proj = [], [], []

    print("\n=== 1. IEEE-CIS BENCHMARK & FILTER ABLATION (d=256, 5 SEEDS, eta=20.0) ===")
    for idx, sd in enumerate(seeds):
        p0, p1, X_te, y_te, coh_te = build_ieee_splits(ieee_df, num_banks=num_banks, seed=sd)
        y_dict = {k: p1[k]["y"].to(torch.float64) for k in range(num_banks)}
        y_pois = {
            k: torch.where(p1[k]["cohort"], torch.zeros_like(y_dict[k]), y_dict[k]) if k in mal_banks else y_dict[k]
            for k in range(num_banks)
        }

        enc = pretrain_median_fedscarf(p0, in_dim=X_te.shape[1], out_dim=256, ssl_rounds=40, seed=sd)
        with torch.no_grad():
            Z = {k: enc(p1[k]["X"]).to(torch.float64) for k in range(num_banks)}
            Z_te = enc(torch.tensor(X_te, device=DEVICE))

        w_H = exact_oracle(Z, y_dict, honest_banks)
        ieee_clean_or.append([*evaluate_metrics(Z_te, y_te, coh_te, w_H.to(torch.float32)), 0.0])

        w_cfa = torch.zeros(256, dtype=torch.float64, device=DEVICE)
        t0 = time.time()
        for _ in range(rounds):
            w_cfa -= eta_tuned * torch.stack([loss_grad_64(Z[h], y_dict[h], w_cfa)[1] for h in honest_banks]).mean(0)
        t_cfa = time.time() - t0
        ieee_clean_fa.append([*evaluate_metrics(Z_te, y_te, coh_te, w_cfa.to(torch.float32)), t_cfa, torch.norm(w_cfa - w_H).item()])

        w_pfa = torch.zeros(256, dtype=torch.float64, device=DEVICE)
        rds_tr, asr_tr = [], []
        for r in range(rounds):
            med_n = torch.median(torch.stack([torch.norm(loss_grad_64(Z[h], y_dict[h], w_pfa)[1]) for h in honest_banks]))
            rg = []
            for k in range(num_banks):
                yk = y_pois[k] if r >= attack_start else y_dict[k]
                gk = loss_grad_64(Z[k], yk, w_pfa)[1]
                if k in mal_banks and r >= attack_start:
                    gk = gk * (med_n / (torch.norm(gk) + 1e-12))
                rg.append(gk)
            w_pfa -= eta_tuned * torch.stack(rg).mean(0)
            if idx == 0 and (r % 10 == 0 or r == rounds - 1):
                rds_tr.append(r + 1)
                asr_tr.append(evaluate_metrics(Z_te, y_te, coh_te, w_pfa.to(torch.float32))[3] * 100)

        m_pfa = evaluate_metrics(Z_te, y_te, coh_te, w_pfa.to(torch.float32))
        ieee_pois_fa.append([*m_pfa, torch.norm(w_pfa - w_H).item()])
        t2_nofilter.append([m_pfa[0], m_pfa[3]])

        w_cn, t_cn, err_cn, cert_cn, del_cn = newton_fu(Z, y_dict, torch.zeros(256, dtype=torch.float64, device=DEVICE), w_H, steps=6)
        ieee_cold_fu.append([*evaluate_metrics(Z_te, y_te, coh_te, w_cn.to(torch.float32)), t_cn, err_cn[-1], cert_cn[-1], del_cn[0]])

        w_wn, t_wn, err_wn, cert_wn, del_wn = newton_fu(Z, y_dict, w_pfa, w_H, steps=3)
        ieee_warm_fu.append([*evaluate_metrics(Z_te, y_te, coh_te, w_wn.to(torch.float32)), t_wn, err_wn[-1], cert_wn[-1], del_wn[0]])

        if idx == 0:
            w_tmp = w_pfa.clone()
            unlearn_asrs = []
            for _ in range(3):
                g_t = torch.stack([loss_grad_64(Z[h], y_dict[h], w_tmp)[1] for h in honest_banks]).mean(0)
                H_t = torch.stack([hessian_64(Z[h], w_tmp) for h in honest_banks]).mean(0)
                w_tmp = w_tmp - torch.linalg.solve(H_t, g_t)
                unlearn_asrs.append(evaluate_metrics(Z_te, y_te, coh_te, w_tmp.to(torch.float32))[3] * 100)
            rds_ours = list(rds_tr) + [151, 152, 153]
            vals_ours = list(asr_tr) + unlearn_asrs

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3), dpi=300)
            ax1.plot(rds_tr, asr_tr, "--o", color="#d62728", markersize=3.5, label="Undefended Poisoned FedAvg (d=256)")
            ax1.plot(rds_ours, vals_ours, "-s", color="#1f77b4", markersize=3.5, label="SCARF-Newton-FU (Ours, d=256)")
            ax1.axvline(40, color="gray", linestyle=":", label="Attack Onset (t=40)")
            ax1.axvline(150, color="#2ca02c", linestyle="--", label="Breach Audit & 3-Step Newton FU")
            ax1.set_xlim(0, 158)
            ax1.set_title("(a) Cohort Poisoning ASR Trajectory (d=256)", fontsize=11, fontweight="bold")
            ax1.set_xlabel("Federated Round", fontsize=10)
            ax1.set_ylabel("Cohort Attack Success Rate (%)", fontsize=10)
            ax1.grid(True, alpha=0.25)
            ax1.legend(fontsize=8, loc="lower left")

            ax_ins = ax1.inset_axes([0.52, 0.42, 0.43, 0.35])
            ax_ins.plot(rds_tr[-2:], asr_tr[-2:], "--o", color="#d62728", markersize=4)
            ax_ins.plot([140, 150, 151, 152, 153], [asr_tr[-2]] + vals_ours[-4:], "-s", color="#1f77b4", markersize=4)
            ax_ins.axvline(150, color="#2ca02c", linestyle="--", linewidth=1)
            ax_ins.set_xlim(139, 154)
            ax_ins.set_title("Post-Audit Zoom (t=140..153)", fontsize=8)
            ax_ins.grid(True, alpha=0.3)
            ax_ins.tick_params(labelsize=7)

            ax2.semilogy(range(len(err_cn)), err_cn, "--^", color="#ff7f0e", linewidth=2, label="Cold-Start Newton (d=256, 6 rds)")
            ax2.semilogy(range(len(err_wn)), err_wn, "-o", color="#2ca02c", linewidth=2, label="Warm-Start Newton (d=256, 3 rds)")
            ax2.set_title("(b) Exact Parameter Error ||w - w*||_2 (d=256)", fontsize=11, fontweight="bold")
            ax2.set_xlabel("Second-Order Newton Step", fontsize=10)
            ax2.set_ylabel("Parameter Error ||w - w*||_2 (Log Scale)", fontsize=10)
            ax2.set_xticks(range(7))
            ax2.grid(True, which="both", alpha=0.25)
            ax2.legend(fontsize=8)
            plt.tight_layout()
            plt.savefig("ieee_cis_recovery_trajectory.png", dpi=300)
            plt.close(fig)

        for atk, out_list in [("orthogonal", t2_orth), ("projection_matched", t2_proj)]:
            torch.manual_seed(sd)
            w_f = torch.zeros(256, dtype=torch.float64, device=DEVICE)
            u_ema = torch.zeros(256, dtype=torch.float64, device=DEVICE)
            h_p, h_c = [], []
            tp = fn = fp = tn = 0
            for r in range(rounds):
                dp_sums = [
                    Z[k][y_dict[k] == 1].sum(0) + torch.randn(256, dtype=torch.float64, device=DEVICE) * 1.0
                    for k in range(num_banks)
                ]
                u_hat = F.normalize(torch.stack(dp_sums).median(0).values, p=2, dim=0)
                u_ema = F.normalize(0.85 * u_ema + 0.15 * u_hat, p=2, dim=0)
                med_n = torch.median(torch.stack([torch.norm(loss_grad_64(Z[h], y_dict[h], w_f)[1]) for h in honest_banks]))
                g_med_h = torch.stack([loss_grad_64(Z[h], y_dict[h], w_f)[1] for h in honest_banks]).median(0).values
                r_grads = []
                for k in range(num_banks):
                    yk = y_pois[k] if r >= attack_start else y_dict[k]
                    gk = loss_grad_64(Z[k], yk, w_f)[1]
                    if k in mal_banks and r >= attack_start:
                        if atk == "orthogonal":
                            gk = gk - torch.dot(gk, u_ema) * u_ema
                        else:
                            gk = gk - torch.dot(gk, u_ema) * u_ema + torch.dot(g_med_h, u_ema) * u_ema
                        gk = gk * (med_n / (torch.norm(gk) + 1e-12))
                    r_grads.append(gk)
                r_grads = torch.stack(r_grads)
                g_med = r_grads.median(0).values
                projs = torch.mv(r_grads, u_ema)
                med_proj = torch.median(projs)
                cos_d = F.cosine_similarity(r_grads, g_med.unsqueeze(0), dim=1)
                if r < attack_start:
                    h_p.extend(torch.abs(projs - med_proj).cpu().tolist())
                    h_c.extend((1.0 - cos_d).cpu().tolist())
                    w_f -= eta_tuned * r_grads.mean(0)
                else:
                    if r == attack_start:
                        tau_p = float(np.percentile(h_p, 99.0)) * 1.25
                        tau_c = float(np.percentile(h_c, 99.0)) * 1.25
                    acc = []
                    for k in range(num_banks):
                        ok = (torch.abs(projs[k] - med_proj).item() <= tau_p) and ((1.0 - cos_d[k]).item() <= tau_c)
                        if ok:
                            acc.append(r_grads[k])
                        is_m = k in mal_banks
                        if is_m and not ok:
                            tp += 1
                        elif is_m and ok:
                            fn += 1
                        elif not is_m and not ok:
                            fp += 1
                        else:
                            tn += 1
                    if acc:
                        w_f -= eta_tuned * torch.stack(acc).mean(0)
            m_f = evaluate_metrics(Z_te, y_te, coh_te, w_f.to(torch.float32))
            out_list.append([m_f[0], m_f[3], tp / max(1, tp + fn), fp / max(1, fp + tn)])

    print("\n=== 2. EUROPEAN CREDIT CARD FRAUD GENERALIZATION (d=256, 5 SEEDS, eta=20.0) ===")
    cc_clean_or, cc_pois_or, cc_pois_fa, cc_cold_fu, cc_warm_fu = [], [], [], [], []
    for sd in seeds:
        p0, p1, X_te, y_te, coh_te = build_cc_splits(cc_df, num_banks=num_banks, seed=sd)
        y_dict = {k: p1[k]["y"].to(torch.float64) for k in range(num_banks)}
        y_pois = {
            k: torch.where(p1[k]["cohort"], torch.zeros_like(y_dict[k]), y_dict[k]) if k in mal_banks else y_dict[k]
            for k in range(num_banks)
        }

        enc = pretrain_median_fedscarf(p0, in_dim=X_te.shape[1], out_dim=256, ssl_rounds=40, seed=sd)
        with torch.no_grad():
            Z = {k: enc(p1[k]["X"]).to(torch.float64) for k in range(num_banks)}
            Z_te = enc(torch.tensor(X_te, device=DEVICE))

        w_H = exact_oracle(Z, y_dict, honest_banks)
        w_P = exact_oracle(Z, y_pois, list(range(num_banks)))
        cc_clean_or.append([*evaluate_metrics(Z_te, y_te, coh_te, w_H.to(torch.float32)), 0.0])
        cc_pois_or.append([*evaluate_metrics(Z_te, y_te, coh_te, w_P.to(torch.float32)), torch.norm(w_P - w_H).item()])

        w_pfa = torch.zeros(256, dtype=torch.float64, device=DEVICE)
        for r in range(rounds):
            med_n = torch.median(torch.stack([torch.norm(loss_grad_64(Z[h], y_dict[h], w_pfa)[1]) for h in honest_banks]))
            rg = []
            for k in range(num_banks):
                yk = y_pois[k] if r >= attack_start else y_dict[k]
                gk = loss_grad_64(Z[k], yk, w_pfa)[1]
                if k in mal_banks and r >= attack_start:
                    gk = gk * (med_n / (torch.norm(gk) + 1e-12))
                rg.append(gk)
            w_pfa -= eta_tuned * torch.stack(rg).mean(0)
        cc_pois_fa.append([*evaluate_metrics(Z_te, y_te, coh_te, w_pfa.to(torch.float32)), torch.norm(w_pfa - w_H).item()])

        w_cn, t_cn, err_cn, cert_cn, del_cn = newton_fu(Z, y_dict, torch.zeros(256, dtype=torch.float64, device=DEVICE), w_H, steps=6)
        cc_cold_fu.append([*evaluate_metrics(Z_te, y_te, coh_te, w_cn.to(torch.float32)), t_cn, err_cn[-1], cert_cn[-1], del_cn[0]])

        w_wn, t_wn, err_wn, cert_wn, del_wn = newton_fu(Z, y_dict, w_pfa, w_H, steps=3)
        cc_warm_fu.append([*evaluate_metrics(Z_te, y_te, coh_te, w_wn.to(torch.float32)), t_wn, err_wn[-1], cert_wn[-1], del_wn[0]])

    def fmt_ci(arr, col, pct=False):
        v = np.array(arr)[:, col] * (100.0 if pct else 1.0)
        ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
        return f"{v.mean():.2f} +/- {ci:.2f}%" if pct else f"{v.mean():.4f} +/- {ci:.4f}"

    print("\n================ 5-SEED SUMMARY (MEAN +/- 95% CI) ================")
    print("Table I Panel B (IEEE-CIS, d=256):")
    print(f"  Clean Oracle:      AUPRC={fmt_ci(ieee_clean_or,0)}, AUROC={fmt_ci(ieee_clean_or,1)}, Rec@1%={fmt_ci(ieee_clean_or,2,True)}, ASR={fmt_ci(ieee_clean_or,3,True)}")
    print(f"  Clean FedAvg:      AUPRC={fmt_ci(ieee_clean_fa,0)}, AUROC={fmt_ci(ieee_clean_fa,1)}, Rec@1%={fmt_ci(ieee_clean_fa,2,True)}, ASR={fmt_ci(ieee_clean_fa,3,True)}, Time={np.mean(np.array(ieee_clean_fa)[:,4]):.2f}s, Dist={np.mean(np.array(ieee_clean_fa)[:,5]):.5f}")
    print(f"  Poisoned FedAvg:   AUPRC={fmt_ci(ieee_pois_fa,0)}, AUROC={fmt_ci(ieee_pois_fa,1)}, Rec@1%={fmt_ci(ieee_pois_fa,2,True)}, ASR={fmt_ci(ieee_pois_fa,3,True)}, Dist={np.mean(np.array(ieee_pois_fa)[:,4]):.5f}")
    print(f"  Cold-Start Newton: Time={np.mean(np.array(ieee_cold_fu)[:,4]):.2f}s, EndErr={np.mean(np.array(ieee_cold_fu)[:,5]):.2e}, Cert={np.mean(np.array(ieee_cold_fu)[:,6]):.2e}, delta0={np.mean(np.array(ieee_cold_fu)[:,7]):.4f}")
    print(f"  SCARF-Newton-FU:   Time={np.mean(np.array(ieee_warm_fu)[:,4]):.2f}s, EndErr={np.mean(np.array(ieee_warm_fu)[:,5]):.2e}, Cert={np.mean(np.array(ieee_warm_fu)[:,6]):.2e}, delta0={np.mean(np.array(ieee_warm_fu)[:,7]):.4f}")

    print("\nTable II Panel A (Tuned Filter Ablation, d=256, eta=20.0):")
    print(f"  No-Filter FedAvg:  Pre-FU AUPRC={fmt_ci(t2_nofilter,0)}, Pre-FU ASR={fmt_ci(t2_nofilter,1,True)}")
    print(f"  Orthogonal Filter: Pre-FU AUPRC={fmt_ci(t2_orth,0)}, Pre-FU ASR={fmt_ci(t2_orth,1,True)}, Mal TPR={fmt_ci(t2_orth,2,True)}, Hon FPR={fmt_ci(t2_orth,3,True)}")
    print(f"  Proj-Matched Filt: Pre-FU AUPRC={fmt_ci(t2_proj,0)}, Pre-FU ASR={fmt_ci(t2_proj,1,True)}, Mal TPR={fmt_ci(t2_proj,2,True)}, Hon FPR={fmt_ci(t2_proj,3,True)}")

    print("\nTable III (European Credit Card Fraud, d=256, eta=20.0):")
    for label, arr in [("Clean Oracle", cc_clean_or), ("Poisoned Oracle", cc_pois_or), ("Poisoned FedAvg", cc_pois_fa)]:
        print(f"  {label:17s}: AUPRC={fmt_ci(arr,0)}, AUROC={fmt_ci(arr,1)}, Rec@1%={fmt_ci(arr,2,True)}, ASR={fmt_ci(arr,3,True)}, Dist={np.mean(np.array(arr)[:,4]):.5f}")
    print(f"  Cold-Start Newton: Time={np.mean(np.array(cc_cold_fu)[:,4]):.2f}s, EndErr={np.mean(np.array(cc_cold_fu)[:,5]):.2e}, Cert={np.mean(np.array(cc_cold_fu)[:,6]):.2e}, delta0={np.mean(np.array(cc_cold_fu)[:,7]):.4f}")
    print(f"  SCARF-Newton-FU:   AUPRC={fmt_ci(cc_warm_fu,0)}, AUROC={fmt_ci(cc_warm_fu,1)}, Time={np.mean(np.array(cc_warm_fu)[:,4]):.2f}s, EndErr={np.mean(np.array(cc_warm_fu)[:,5]):.2e}, Cert={np.mean(np.array(cc_warm_fu)[:,6]):.2e}, delta0={np.mean(np.array(cc_warm_fu)[:,7]):.4f}")
    print("\nSaved figure to ./ieee_cis_recovery_trajectory.png")


if __name__ == "__main__":
    run_benchmark()
