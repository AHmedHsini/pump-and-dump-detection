"""Apprentissage profond (sujet II.C) : DNN, LSTM, GRU, TCN et SNN en PyTorch.

Idée commune à tous les modèles
-------------------------------
Pour un événement e = (h, c*, tau) :
  1. on encode l'historique H_h(tau) = les L <= 8 dernières cibles du canal h
     -> chaque élément l a un vecteur e_l (embedding de la crypto + ses stats) ;
  2. on résume l'historique en un vecteur z_h (moyenne, LSTM, GRU, TCN ou attention) ;
  3. pour chaque candidat c, un score s(c) = MLP([x_c, q_c, z_h, q_c * z_h]) ;
  4. perte softmax PAR ÉVÉNEMENT : L = -log( exp s(c*) / sum_c exp s(c) ).

SNN [A1] : attention positionnelle
    alpha_l = softmax_l( q_c^T W e_l + p_{L-l} ),   z_h = sum_l alpha_l e_l
p_{L-l} est un biais appris qui dépend seulement de la DISTANCE (L-l) entre l'élément
et le présent. Il permet de donner du poids à un pump vieux de 3 crans sans passer
par les 2 intermédiaires (« corrélation à saut »), ce qu'un RNN fait mal.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .features import PROFILE_COLS, build_sequences
from .metrics import evaluate


# ===================================================================== données
class EventData:
    """Met les données sous forme de tenseurs : 1 événement = 1 « liste » de candidats."""

    def __init__(self, df: pd.DataFrame, feat_cols: list[str]):
        self.feat_cols = feat_cols
        tr = df[df.split == "train"]
        self.mu = tr[feat_cols].mean()
        self.sd = tr[feat_cols].std().replace(0, 1)
        self.seqs, self.coin2id = build_sequences(df)
        self.n_coins = len(self.coin2id) + 1
        self.df = df
        self.groups = {s: self._pack(df[df.split == s]) for s in ("train", "valid", "test")}

    def wv_matrix(self):
        """Matrice (n_coins x 8) : ligne de wv_embedding.pkl pour chaque crypto de NOTRE vocabulaire.

        Nécessite la table crypto -> ligne de [A1] (data/raw/coin2id_a1.csv), extraite des fichiers
        train_sample / test_sample de [A1] par reproduction_tf1/extract_coin_mapping.py.
        Les cryptos absentes du vocabulaire de [A1] reçoivent un vecteur nul (inconnu).
        """
        from .data_loading import load_coin2id_a1, load_wv_embedding
        W = load_wv_embedding()
        m = load_coin2id_a1()
        M = np.zeros((self.n_coins, W.shape[1]), dtype=np.float32)
        for coin, i in self.coin2id.items():
            if coin in m and 0 < m[coin] < len(W):
                M[i] = W[m[coin]]
        self.wv_coverage = float((np.abs(M[1:]).sum(1) > 0).mean())
        return M

    def _pack(self, d: pd.DataFrame):
        X = ((d[self.feat_cols] - self.mu) / self.sd).fillna(0).clip(-10, 10).values.astype(np.float32)
        P = ((d[PROFILE_COLS] - self.mu[PROFILE_COLS]) / self.sd[PROFILE_COLS]).fillna(0).values.astype(np.float32)
        cid = d.coin.map(self.coin2id).values
        out = []
        for eid, idx in d.groupby("event_id", sort=True).indices.items():
            s_ids, s_f, s_m = self.seqs[eid]
            out.append(dict(eid=eid, x=X[idx], p=P[idx], cid=cid[idx], y=d.label.values[idx],
                            s_ids=s_ids, s_f=s_f, s_m=s_m))
        return out

    @staticmethod
    def collate(batch):
        C = max(len(b["y"]) for b in batch)
        B = len(batch)
        F_ = batch[0]["x"].shape[1]
        P_ = batch[0]["p"].shape[1]
        x = torch.zeros(B, C, F_); p = torch.zeros(B, C, P_)
        cid = torch.zeros(B, C, dtype=torch.long); y = torch.zeros(B, C); m = torch.zeros(B, C, dtype=torch.bool)
        for i, b in enumerate(batch):
            n = len(b["y"])
            x[i, :n] = torch.from_numpy(b["x"]); p[i, :n] = torch.from_numpy(b["p"])
            cid[i, :n] = torch.from_numpy(b["cid"]); y[i, :n] = torch.from_numpy(b["y"].astype(np.float32))
            m[i, :n] = True
        s_ids = torch.from_numpy(np.stack([b["s_ids"] for b in batch]))
        s_f = torch.from_numpy(np.stack([b["s_f"] for b in batch]))
        s_m = torch.from_numpy(np.stack([b["s_m"] for b in batch]))
        return dict(x=x, p=p, cid=cid, y=y, mask=m, s_ids=s_ids, s_f=s_f, s_m=s_m)


# ==================================================================== modèles
class Ranker(nn.Module):
    """encoder ∈ {'dnn', 'lstm', 'gru', 'tcn', 'snn'} ; use_coin_id=False -> variante démarrage à froid."""

    def __init__(self, n_feats, n_prof, n_coins, encoder="snn", d=16, L=config.MAX_SEQ_LEN,
                 use_coin_id=True, use_position=True, dropout=0.2, wv_matrix=None):
        super().__init__()
        self.encoder, self.use_coin_id, self.use_position, self.L = encoder, use_coin_id, use_position, L
        self.coin_emb = nn.Embedding(n_coins, d, padding_idx=0)
        # Variante SNN_S de [A1] : embedding de mots pré-entraîné (SkipGram sur Telegram), FIGÉ comme
        # dans le code TF1 (tf.constant), puis projeté de 8 vers d dimensions par une couche apprise.
        self.wv = None
        if wv_matrix is not None:
            self.wv = nn.Embedding.from_pretrained(torch.as_tensor(wv_matrix, dtype=torch.float32), freeze=True, padding_idx=0)
            self.wv_proj = nn.Linear(wv_matrix.shape[1], d, bias=False)
        self.prof_proj = nn.Linear(n_prof, d)            # stats de la crypto -> même espace
        if encoder in ("lstm", "gru"):
            self.rnn = (nn.LSTM if encoder == "lstm" else nn.GRU)(d, d, batch_first=True)
        if encoder == "tcn":
            self.tcn = nn.ModuleList([nn.Conv1d(d, d, 2, dilation=k) for k in (1, 2, 4)])
        if encoder == "snn":
            self.W = nn.Linear(d, d, bias=False)           # q_c^T W e_l
            self.pos_bias = nn.Parameter(torch.zeros(L))   # p_{L-l}
        self.mlp = nn.Sequential(nn.Linear(n_feats + 3 * d, 64), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.last_alpha = None

    def embed(self, ids, prof):
        if self.wv is not None:                       # SNN_S : identité = embedding de mots
            return self.prof_proj(prof) + self.wv_proj(self.wv(ids))
        e = self.prof_proj(prof)
        if self.use_coin_id:
            e = e + self.coin_emb(ids)
        return e

    def encode_history(self, E, m, q):
        """E : (B, L, d) éléments de l'historique ; m : (B, L) masque ; q : (B, C, d) requêtes."""
        B, C, d = q.shape
        n = m.sum(1, keepdim=True).clamp(min=1)
        if self.encoder == "dnn":                        # moyenne des embeddings
            z = (E * m.unsqueeze(-1)).sum(1) / n
            return z.unsqueeze(1).expand(B, C, d)
        if self.encoder in ("lstm", "gru"):              # dernier état caché (séquence remplie à gauche)
            out, _ = self.rnn(E * m.unsqueeze(-1))
            return out[:, -1].unsqueeze(1).expand(B, C, d)
        if self.encoder == "tcn":                        # convolutions causales dilatées
            h = (E * m.unsqueeze(-1)).transpose(1, 2)
            for conv in self.tcn:
                h = F.relu(conv(F.pad(h, (conv.dilation[0], 0)))) + h
            return h[:, :, -1].unsqueeze(1).expand(B, C, d)
        # ---- SNN : attention positionnelle, une distribution alpha par candidat
        logits = torch.einsum("bcd,bld->bcl", q, self.W(E))          # q_c^T W e_l
        if self.use_position:
            logits = logits + self.pos_bias.flip(0)                  # position l -> p_{L-l}
        logits = logits.masked_fill(~m.bool().unsqueeze(1), -1e9)
        alpha = torch.softmax(logits, dim=-1) * (m.sum(1) > 0).float().view(B, 1, 1)
        self.last_alpha = alpha.detach()
        return torch.einsum("bcl,bld->bcd", alpha, E)

    def forward(self, b):
        q = self.embed(b["cid"], b["p"])                 # (B, C, d)
        E = self.embed(b["s_ids"], b["s_f"])             # (B, L, d)
        z = self.encode_history(E, b["s_m"], q)
        h = torch.cat([b["x"], q, z, q * z], dim=-1)
        s = self.mlp(h).squeeze(-1)
        return s.masked_fill(~b["mask"], -1e9)


def listwise_loss(scores, y, mask):
    """Perte softmax par événement (un seul positif par liste)."""
    logp = torch.log_softmax(scores, dim=-1)
    return -(logp * y).sum(-1).mean()


# ================================================================ entraînement
def _batches(groups, bs, shuffle, rng):
    idx = np.arange(len(groups))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield EventData.collate([groups[j] for j in idx[i:i + bs]])


@torch.no_grad()
def predict(model, groups, bs=64):
    model.eval()
    eids, ys, ss = [], [], []
    for i in range(0, len(groups), bs):
        chunk = groups[i:i + bs]
        b = EventData.collate(chunk)
        s = model(b)
        for k, g in enumerate(chunk):
            n = len(g["y"])
            eids.append(np.full(n, g["eid"])); ys.append(g["y"]); ss.append(s[k, :n].numpy())
    return np.concatenate(eids), np.concatenate(ys), np.concatenate(ss)


def train_model(data: EventData, encoder="snn", seed=0, epochs=30, lr=1e-3, bs=32,
                patience=6, verbose=False, pos_lr_mult=30.0, **kw):
    """Entraîne sur train, early stopping sur la validation (HR@10), renvoie le meilleur modèle."""
    config.set_seed(seed)
    rng = np.random.default_rng(seed)
    n_feats = len(data.feat_cols)
    if kw.pop("use_wv", False):
        kw["wv_matrix"] = data.wv_matrix()
    model = Ranker(n_feats, len(PROFILE_COLS), data.n_coins, encoder=encoder, **kw)
    # le biais de position n'a que L paramètres : on lui donne un pas d'apprentissage plus grand,
    # sinon il reste presque à 0 et l'ablation « sans position » ne change rien
    pos = [p for n, p in model.named_parameters() if n == "pos_bias"]
    rest = [p for n, p in model.named_parameters() if n != "pos_bias"]
    groups = [{"params": rest}] + ([{"params": pos, "lr": lr * pos_lr_mult, "weight_decay": 0.0}] if pos else [])
    opt = torch.optim.Adam(groups, lr=lr, weight_decay=1e-4)
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(epochs):
        model.train()
        tot = 0
        for b in _batches(data.groups["train"], bs, True, rng):
            opt.zero_grad()
            loss = listwise_loss(model(b), b["y"], b["mask"])
            loss.backward()
            opt.step()
            tot += loss.item()
        v = evaluate(*predict(model, data.groups["valid"]))["HR@10"]
        hist.append({"epoch": ep, "train_loss": tot, "valid_HR@10": v})
        if verbose:
            print(f"epoch {ep:2d}  loss={tot:.2f}  valid HR@10={v:.3f}")
        if v > best:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def run_seeds(data, encoder, seeds=config.SEEDS, **kw):
    """Entraîne avec plusieurs graines et évalue sur le TEST (une seule fois par modèle final)."""
    runs, scores, models = [], [], []
    for s in seeds:
        m, _ = train_model(data, encoder, seed=s, **kw)
        e, y, sc = predict(m, data.groups["test"])
        runs.append(evaluate(e, y, sc))
        scores.append(sc)
        models.append(m)
    return runs, (e, y, np.mean(scores, axis=0)), models
