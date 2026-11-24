# Formulaire du projet — chaque formule, d'où elle vient, pourquoi on l'utilise

> Une ligne par formule. Le détail (lecture des résultats, graphiques) est dans le notebook indiqué.

## Statistique descriptive et tests

| formule | origine | pourquoi ici | NB |
|---|---|---|---|
| $D = \sup_x \lvert \hat F_1(x) - \hat F_2(x)\rvert$ (Kolmogorov–Smirnov) | Kolmogorov 1933, Smirnov 1939–48 | comparer **toute** la loi des capitalisations des cibles à celle des autres cryptos, sans hypothèse de loi | 01 |
| $\cos(u,v) = u^\top v / (\lVert u\rVert\lVert v\rVert)$ | géométrie ; recherche d'information (Salton, années 1970) | comparer des **profils** de cryptos indépendamment de leur taille | 03, 04 |
| $S_{\text{intra}}(h) = \binom{n_h}{2}^{-1}\sum_{i<j}\cos(x_{c_i},x_{c_j})$ | sujet / [A1] | ressemblance moyenne des cibles d'un canal | 03 |
| $\hat p = (1 + \#\{\bar S^{(b)} \ge \bar S\})/(B+1)$ (permutation) | Fisher 1935, Pitman 1937 ; « +1 » Davison & Hinkley 1997 | loi de $\bar S$ sous $H_0$ inconnue → on la fabrique en permutant | 03, 04 |
| $t = \overline{CAR}/(s/\sqrt N)$ (Student) | Gosset « Student » 1908 | tester E[CAR] = 0 | 02 |
| $W^+ = \sum R_i \mathbf 1\{CAR_i>0\}$ (Wilcoxon) | Wilcoxon 1945 | même test, robuste aux queues épaisses | 02 |
| McNemar : $b \sim \mathcal B(b+c, 1/2)$ | McNemar 1947 | comparer 2 modèles sur les **mêmes** événements | 07, 08 |
| Bootstrap apparié | Efron 1979 | IC à 95 % de la différence de HR@10 | 07, 08 |
| $DM = \bar d/\sqrt{\widehat{\text{Var}}(\bar d)}$, $d_t = \lvert e_{1t}\rvert - \lvert e_{2t}\rvert$ | Diebold & Mariano 1995 ; Harvey, Leybourne & Newbold 1997 | dire si une différence de MAE entre prévisions est réelle | 09 |

## Étude d'événement

| formule | origine | pourquoi ici | NB |
|---|---|---|---|
| $r_{c,t} = \alpha_c + \beta_c r_{m,t} + \varepsilon_{c,t}$ | Sharpe 1963 (market model) ; Fama-Fisher-Jensen-Roll 1969 ; MacKinlay 1997 | retirer la part du rendement due au marché (BTC) | 02 |
| $AR_{c,t} = r_{c,t} - \hat\alpha_c - \hat\beta_c r_{m,t}$, $CAR = \sum AR$ | MacKinlay 1997 | mesurer le **pré-pump** (achats d'initiés) | 02 |
| $z^V_t = (\log V_t - \hat\mu)/\hat\sigma$ | score z | volume anormal comparable entre cryptos | 02, 06 |
| demi-vie du dump : temps pour perdre la moitié du gain | analogie physique | vitesse de l'effondrement | 02 |

## Réseau de coordination [A2]

| formule | origine | pourquoi ici | NB |
|---|---|---|---|
| trait $j = (c, \lfloor\tau/\Delta\rfloor)$ | [A2] (traits de synchronisation) | « même crypto, même moment » | 04 |
| $A_{uj} = tf_{uj}\log(\lvert U\rvert/df_j)$ (TF-IDF) | Spärck Jones 1972 (idf), Salton | les coïncidences **rares** pèsent plus | 04 |
| $Q = \frac{1}{2m}\sum[W_{uv} - k_uk_v/2m]\mathbf 1\{c_u=c_v\}$ | Newman & Girvan 2004 ; Louvain : Blondel et al. 2008 | trouver des groupes de canaux plus liés que par hasard | 04 |

## Séries temporelles

| formule | origine | pourquoi ici | NB |
|---|---|---|---|
| $r_t = \log P_t - \log P_{t-1}$ | Osborne 1959, Black–Scholes 1973 | rendements stationnaires et additifs | 05, 09 |
| ADF : $\Delta r_t = a + \gamma r_{t-1} + \sum\delta_i\Delta r_{t-i}$, $H_0:\gamma=0$ | Dickey & Fuller 1979 ; Said & Dickey 1984 | stationnarité ($H_0$ = non stationnaire) | 05, 09 |
| KPSS, $H_0$ = stationnaire | Kwiatkowski, Phillips, Schmidt & Shin 1992 | hypothèse nulle **opposée** à ADF : contrôle croisé | 05, 09 |
| $Q = T(T+2)\sum\hat\rho_k^2/(T-k)$ (Ljung–Box) | Ljung & Box 1978 | autocorrélation (sur $r_t$) et effet ARCH (sur $r_t^2$) | 05, 09 |
| ARMA(p,q) : $r_t = \mu + \sum\phi_i r_{t-i} + \varepsilon_t + \sum\theta_j\varepsilon_{t-j}$ | Yule 1927, Slutsky 1927, Wold 1938, Box & Jenkins 1970 | partie « moyenne » | 05 |
| ARIMA $\phi(B)(1-B)y_t = c + \theta(B)\varepsilon_t$ ; SARIMA avec $\Phi(B^{24}), \Theta(B^{24})$ | Box & Jenkins 1970 | prévision ; saisonnalité de 24 h | 09 |
| ARIMAX : + $\gamma x_t$ (sentiment) | Box & Tiao 1975 | tester l'apport du sentiment Telegram | 09 |
| $\text{AIC} = 2k - 2\log\hat L$ | Akaike 1974 | choisir (p, q) sans sur-ajuster | 05, 09 |
| $\sigma_t^2 = \omega + \alpha\varepsilon_{t-1}^2 + \beta\sigma_{t-1}^2$, $\eta_t\sim t_\nu$ (GARCH-Student) | Engle 1982 (ARCH), **Bollerslev 1986** (GARCH), 1987 (Student) | volatilité groupée + queues épaisses ; résidus $\hat\eta_t$ normalisés pour la détection | 05, 06 |
| demi-vie de volatilité $= \log 0{,}5/\log(\alpha+\beta)$ | propriété d'un AR(1) | traduire la persistance en heures | 05 |
| $S_t = \max(0, S_{t-1} + u_t - k)$, alarme si $S_t > h$ (CUSUM) | Page 1954 ; optimalité : Lorden 1971, Moustakides 1986 | accumuler les petits écarts répétés du pré-pump | 06, 10 |
| ARL₀ = durée moyenne avant fausse alarme | Page 1954 | régler $h$ en « fausses alarmes par mois » | 06 |
| $s(x) = 2^{-E[h(x)]/c(n)}$ (Isolation Forest) | Liu, Ting & Zhou 2008 | détection d'anomalies non supervisée, multivariée | 06 |
| VADER : compound $= S/\sqrt{S^2+15}$ | Hutto & Gilbert 2014 | sentiment de textes courts de réseaux sociaux | 09 |
| Chronos | Ansari et al. 2024 (Amazon) | modèle de fondation, prévision *zero-shot* + quantiles | 09 |

## Apprentissage automatique

| formule | origine | pourquoi ici | NB |
|---|---|---|---|
| $\text{HR@}k = \frac1N\sum\mathbf 1\{\rho_i\le k\}$ | systèmes de recommandation ; [A1] | « la cible est-elle dans les k premiers ? » | 07, 08 |
| AUC-PR / average precision | recherche d'information ; Davis & Goadrich 2006 | qualité des scores quand les positifs sont rares | 07, 08 |
| $P(y=1\mid x) = \sigma(w^\top x + b)$ + pénalité $\lVert w\rVert^2/2C$ | Berkson 1944, Cox 1958 ; Tikhonov | modèle linéaire interprétable | 07 |
| $\hat f = \frac1B\sum T_b$ (Random Forest), Gini $1-\sum p_k^2$ | CART : Breiman et al. 1984 ; RF : Breiman 2001 | moyenne d'arbres décorrélés : moins de variance | 07 |
| $\hat f_M = \sum\eta T_m$, $T_m \approx -\partial L/\partial f$ (gradient boosting) | Friedman 2001 ; XGBoost : Chen & Guestrin 2016 ; LightGBM : Ke et al. 2017 | arbres en série qui corrigent les erreurs | 07 |
| $L = -\sum_i\log\frac{e^{s(c_i^\star)}}{\sum_c e^{s(c)}}$, gradient $p_c - y_c$ | ListNet : Cao et al. 2007 ; [A1] | apprendre « qui est le premier de la liste » | 07, 08 |
| $f(x) = \phi_0 + \sum\phi_j(x)$, $\phi_j$ = valeur de Shapley | Shapley 1953 ; SHAP : Lundberg & Lee 2017 ; TreeSHAP 2020 | justifier une alerte (XAI), global et local | 07 |

## Apprentissage profond

| formule | origine | pourquoi ici | NB |
|---|---|---|---|
| $e(c) = E_{id}[c] + W_p x_c$ (embedding) | Bengio et al. 2003 ; Mikolov et al. 2013 | représenter une crypto par un vecteur | 08 |
| LSTM : portes $f, i, o$ ; $C_t = f_t\odot C_{t-1} + i_t\odot\tilde C_t$ | Hochreiter & Schmidhuber 1997 | mémoire de l'historique du canal | 08, 09 |
| GRU : $h_t = (1-u_t)\odot h_{t-1} + u_t\odot\tilde h_t$ | Cho et al. 2014 | version allégée du LSTM | 08 |
| TCN : $y_t = \sum_i w_i x_{t-d\,i}$, $d = 1,2,4$ | WaveNet : van den Oord et al. 2016 ; TCN : Bai, Kolter & Koltun 2018 | convolutions causales dilatées | 08 |
| $\alpha_l = \text{softmax}_l(q_c^\top W e_l + p_{L-l})$, $z_h = \sum\alpha_l e_l$ | attention : Bahdanau et al. 2015, Luong et al. 2015 ; SNN : [A1] | chaque candidat interroge l'historique ; $p_{L-l}$ = corrélation à saut | 08 |
| Adam, dropout, early stopping | Kingma & Ba 2015 ; Srivastava et al. 2014 | entraînement stable, éviter le sur-apprentissage | 08 |

## Réglementation (notebook 00)

- **MAR** — Règlement (UE) n° 596/2014 : interdit la manipulation de marché pour les instruments financiers.
- **MiCA** — Règlement (UE) 2023/1114, titre VI (art. 86–92) : art. 91 interdiction de la manipulation de marché ; art. 92 obligation pour les plateformes de **prévenir, détecter et signaler** les abus (STOR).
