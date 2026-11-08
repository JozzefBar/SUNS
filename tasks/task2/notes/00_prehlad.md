# Zadanie 2: prehľad riešenia

Poznámky na učenie a obhajobu. Ku každému skriptu je samostatný súbor (`01_` až `07_`). Tento súbor dáva celkový obraz: čo kde je, ako tečú dáta a čo znamenajú metriky.

Odkazy na riadky (napr. `models.py:59`) platia pre rozdelené skripty v `tasks/task2/`. Po spojení do `task2.py` sa riadky posunú, vtedy hľadaj podľa názvu funkcie, tie ostanú rovnaké.

---

## 1. Čo riešime

Predpovedáme koncentráciu CO (`co`, mg/m³) z odoziev 5 chemických senzorov, teploty, vlhkosti a času merania. Je to **regresia**: výstup je číslo, nie trieda. Preto:

- namiesto úspešnosti (accuracy) máme **MSE, RMSE a R²**,
- namiesto konfúznej matice kreslíme **reziduály**,
- R² píšeme ako desatinné číslo (0,956), nikdy v percentách. Zadanie na to upozorňuje v poznámke pod čiarou.

---

## 2. Súbory a kto koho používa

```
preprocessing.py      základ: načítanie, čistenie, kódovanie, rozdelenie, škálovanie
   │                  + PLOTS_DIR a add_title (spoločné pre grafy)
   ├── models.py      strom, les, SVR, vyhodnotenie, reziduály
   │      │           + evaluate a plot_residuals (používajú ich ďalšie skripty)
   │      ├── feature_selection.py   výber príznakov (korelácia, les, PCA)
   │      └── neural_network.py      neurónová sieť (bonus)
   ├── dim_reduction.py              3D grafy a PCA na 3 komponenty
   ├── eda.py                        EDA, 5 vzťahov (bonus)
   └── clustering.py                 K-means a model pre každý zhluk (bonus)
```

Každý skript sa spúšťa samostatne a všetky grafy ukladá do `tasks/task2/plots/`:

```bash
cd tasks/task2
../../.venv/bin/python preprocessing.py
../../.venv/bin/python models.py            # cca 30 s, najdlhšie trvá SVR s C = 300
../../.venv/bin/python dim_reduction.py
../../.venv/bin/python feature_selection.py
../../.venv/bin/python eda.py
../../.venv/bin/python clustering.py
../../.venv/bin/python neural_network.py    # 4 siete, niekoľko desiatok sekúnd
```

Všetko má pevný `random_state` alebo `torch.manual_seed`, takže pri každom spustení vyjdú rovnaké čísla.

---

## 3. Tok dát (rovnaký vo všetkých skriptoch)

```
air_quality.csv                         9 507 riadkov, 14 stĺpcov
  │ remove_outliers()
  │   drop_duplicates                  −150  →  9 357
  │   teplota > 40 °C                  −59   →  9 298
  │ handle_missing()
  │   zmazať stĺpce instant, date
  │   dropna: riadky bez senzorov      −366  →  8 932
  │           riadky bez co            −1 635 → 7 297  (76,8 % pôvodných)
  │ encode()
  │   one-hot season → 4 stĺpce 0/1          14 vstupov + co
  │ split_data()
  │   train_test_split 80/20, random_state=42
  │   → X_train 5 837 × 14, X_test 1 460 × 14, y_train, y_test
  │ scale()
  │   StandardScaler.fit(X_train) → transform(X_train), transform(X_test)
  ▼
modely (y sa neškáluje)
```

14 vstupov: `month`, `hour`, `weekday`, `sensor_co`, `sensor_nmhc`, `sensor_nox`, `sensor_no2`, `sensor_o3`, `temperature`, `humidity`, `season_autumn`, `season_spring`, `season_summer`, `season_winter`.

**Zlaté pravidlo celého zadania:** všetko, čo sa „učí“ z dát (scaler, PCA, korelácie na výber, les na dôležitosť, K-means), sa nastavuje **len na trénovacej množine**. Testovacia sa iba transformuje alebo predpovedá. Inak by testovacie dáta „presiakli“ do trénovania (data leakage) a výsledky by boli falošne dobré.

---

## 4. Mapa: bod zadania → kód → graf → dokumentácia

| Bod zadania | Body | Súbor | Kde v kóde | Graf | Sekcia docs |
|---|---|---|---|---|---|
| príprava dát | 1 | preprocessing.py | `remove_outliers`, `handle_missing`, `encode` | outliers_sorted.png | 1.1–1.4 |
| rozdelenie, X/y, normalizácia | – | preprocessing.py | `split_data`, `scale` | – | 1.5 |
| rozhodovací strom | 0,5 | models.py | `TREE_EXPERIMENTS` | – | 2.2 |
| vizualizácia stromu | 0,5 | models.py | `plot_small_tree` | tree_depth3.png | 2.2 |
| ensemble (náhodný les) | 0,5 | models.py | `FOREST_EXPERIMENTS` | – | 2.3 |
| dôležitosť príznakov | 0,5 | models.py | `plot_importance` | forest_importance.png | 2.3 |
| SVM | 1 | models.py | `SVR_EXPERIMENTS` | – | 2.4 |
| vyhodnotenie, reziduály, porovnanie | 1 | models.py | `evaluate`, `plot_residuals`, `plot_comparison` | residuals_tree/forest/svr.png, model_comparison.png | 2.1, 2.5 |
| 3D graf pôvodných príznakov | 1 | dim_reduction.py | `RAW_FEATURES`, `plot_3d` | scatter3d_raw.png | 3.1 |
| 3D graf po PCA | 1 | dim_reduction.py | `run_pca`, `plot_3d` | scatter3d_pca.png | 3.2, 3.3 |
| výber podľa korelácie | 1 | feature_selection.py | `select_by_correlation` | correlation_matrix.png | 4.1 |
| výber podľa dôležitosti | 1 | feature_selection.py | `select_by_importance` | – | 4.2 |
| výber podľa variancie (PCA) | 1 | feature_selection.py | `plot_pca_variance`, `PCA(0.95)` | pca_variance.png | 4.3 |
| porovnanie výberov | – | feature_selection.py | `__main__`, `plot_residuals_comparison` | residuals_selection.png | 4.4 |
| EDA (bonus) | 1 | eda.py | celý `__main__` | eda.png | 5.1 |
| zhlukovanie, 3D graf (bonus) | 1 | clustering.py | `choose_k`, `plot_clusters` | clusters_3d.png | 5.2 |
| model pre každý zhluk (bonus) | 1 | clustering.py | slučka v `__main__` | – | 5.2 |
| neurónová sieť (bonus) | 1 | neural_network.py | `build_network`, `train_network` | nn_history.png, residuals_nn.png | 5.3 |

---

## 5. Výsledky v kocke

| Model | R² train | R² test | RMSE test (mg/m³) |
|---|---|---|---|
| vždy priemer (porovnanie) | – | 0,000 | 1,443 |
| strom, `min_samples_leaf = 20` | 0,928 | 0,908 | 0,436 |
| les, 100 stromov, `max_features = sqrt` | 0,990 | 0,939 | 0,356 |
| **SVR, RBF, C = 100** | 0,972 | **0,956** | **0,302** |
| neurónová sieť 64, 32 | 0,961 | 0,945 | 0,338 |

Výber príznakov pre SVR (R² test): všetky 14 → 0,956, PCA 95 % (8 komponentov) → 0,943, les 95 % (8 príznakov) → 0,937, korelácia (6) → 0,928, korelácia bez dvojíc (4) → 0,908.

Zhlukovanie: k = 5, štyri zhluky sú ročné obdobia a piaty sú znečistené hodiny. Modely pre jednotlivé zhluky majú spolu R² 0,952, jeden model na všetkých dátach 0,956.

---

## 6. Metriky: ľudsky aj technicky

**Reziduál** = skutočná hodnota − predpoveď = `y − ŷ`.
- Ľudsky: o koľko sa model pomýlil a ktorým smerom.
- Kladný reziduál znamená, že model **podhodnotil** (skutočnosť bola vyššia). Záporný znamená, že nadhodnotil.

**MSE** (mean squared error) = priemer z `(y − ŷ)²`.
- Technicky: chyby sa umocnia, takže veľké chyby sa trestajú oveľa viac než malé. Jednotka je (mg/m³)², preto sa ťažko číta.
- V kóde: `mean_squared_error(y, prediction)`, `models.py:63`.

**RMSE** = √MSE.
- Ľudsky: „typická“ chyba v mg/m³. SVR sa mýli zhruba o 0,3 mg/m³ pri priemernom CO okolo 2 mg/m³.
- V kóde: `models.py:64`.

**R²** = 1 − (súčet štvorcov chýb modelu) / (súčet štvorcov odchýlok od priemeru).
- Ľudsky: o koľko je model lepší než „hlúpy“ model, ktorý vždy povie priemer.
  - 1 = dokonalý model,
  - 0 = rovnaký ako priemer,
  - záporné = horší než priemer.
- Príklad: priemerový model má RMSE 1,443, teda MSE ≈ 2,08. SVR má MSE 0,091. Pomer 0,091 / 2,08 ≈ 0,044, takže R² ≈ 1 − 0,044 = 0,956. SVR teda nechá „nevysvetlené“ len asi 4,4 % rozptylu CO.
- Prečo nie v %: R² nie je úspešnosť a môže byť záporné.
- V kóde: `r2_score(y, prediction)`, `models.py:65`.

**Prečo reziduály podľa predikcie, a nie y vs ŷ:**
- Zadanie to výslovne chce.
- V grafe reziduálov je vidieť **vzor chýb**. U nás má tvar **lievika**: čím vyššia predpoveď, tým väčší rozptyl chýb. Odborne sa tomu hovorí heteroskedasticita.
- Pri vysokom CO (nad 5 mg/m³) sú reziduály v priemere kladné, takže modely vysoké hodnoty **podhodnocujú**. Takých hodín je v dátach málo a modely ich majú z čoho učiť len málo.

---

## 7. Rozhodnutia, ktoré treba vedieť obhájiť (podrobne v ďalších súboroch)

1. **Teplota nad 40 °C zmazaná (59 riadkov).** Popis stĺpca v PDF dáva rozsah −5 až 40 °C bez slova „približne“, kým senzory „približne“ majú. Viac v `01_preprocessing.md`.
2. **`co` sa nečistí od outlierov.** Je to cieľ a vysoké CO je reálny smog. IQR by zmazalo 215 hodín, presne tie, ktoré chceme vedieť predpovedať.
3. **`date` zmazaný.** Má 391 hodnôt, one-hot by pridal 391 stĺpcov a zadanie pred tým varuje. `month` a `weekday` z neho už sú.
4. **One-hot len pre `season`.** `month`, `hour` a `weekday` ostali ako čísla, inak by pribudlo 43 stĺpcov.
5. **Výstup sa neškáluje.** Chce to zadanie a RMSE tak vychádza priamo v mg/m³.
6. **Najlepšie nastavenie vyberám podľa R² na teste.** Zadanie hovorí, že validačná množina netreba. Výnimka je sieť: tá validačnú množinu má (kvôli EarlyStopping), preto sa vyberá podľa validačnej chyby.
7. **Ďalej sa pracuje so SVR (C = 100),** lebo má najlepšie R² na teste.

---

## 8. Najpravdepodobnejšie otázky (krátke odpovede, detaily v súboroch)

- **Prečo regresia a nie klasifikácia?** CO je spojité číslo v mg/m³.
- **Prečo nie konfúzna matica ako v zadaní 1?**
  - Zadanie 1 bola klasifikácia: výstup bol trieda a predpoveď buď trafila, alebo netrafila. Konfúzna matica to spočíta pre každú dvojicu tried.
  - Tu je výstup číslo a presne sa netrafí takmer nikdy. Dôležité je, o koľko sa model pomýlil.
  - Ako to vyzerá (vymyslené dáta, reálne spustené): skutočné `co` je 1,2 / 2,5 / 0,8 / 4,1 / 1,9 a model predpovie 1,3 / 2,4 / 0,9 / 3,8 / 2,0.

    | Model | Presné zhody | MSE | RMSE | R² |
    |---|---|---|---|---|
    | dobrý (vyššie) | 0 % | 0,026 | 0,161 | 0,981 |
    | vždy priemer | 0 % | 1,340 | 1,158 | 0,000 |
    | horší než priemer | 0 % | 5,710 | 2,390 | −3,261 |

    Úspešnosť by dala všetkým trom 0 %, hoci prvý model je výborný.
  - Úlohu konfúznej matice (kde a ako sa model mýli) preberá graf reziduálov.
  - Na cvičení 1, slajd 9 je regresia opísaná ako „predikcia číselného výstupu“.
- **Čo je R² a prečo nie v %?** Porovnanie s modelom, ktorý vždy povie priemer. Môže byť záporné, takže to nie je úspešnosť.
- **Prečo scaler len na train?** Aby testovacie dáta neovplyvnili trénovanie (data leakage).
- **Prečo strom netreba škálovať?** Strom porovnáva hodnoty s prahom. Škálovanie nemení poradie hodnôt, takže strom spraví rovnaké delenia.
- **Prečo je les pretrénovaný a aj tak lepší než strom?** Každý strom lesa je pretrénovaný inak a priemer z nich chyby čiastočne vyruší.
- **Prečo zlyhalo polynomiálne jadro stupňa 2?** Pri `coef0 = 0` platí f(x) = f(−x). Viac v `02_models.md`.
- **Čo sú vrstvy v PCA grafe?** Ročné obdobia, vznikli z one-hot stĺpcov.
- **Prečo výber príznakov nepomohol?** Model využíva aj slabšie príznaky (teplota, vlhkosť) v kombinácii so senzormi a korelácia to nevidí.
- **Prečo zhluky kopírujú obdobia?** Štandardizované one-hot stĺpce robia medzi obdobiami veľkú vzdialenosť.
- **Čo sa zmenilo na sieti oproti zadaniu 1?** Lineárny výstup a `MSELoss` namiesto sigmoidu a cross-entropy, metriky MSE/RMSE/R² namiesto úspešnosti.

---

## 9. Prezentácie zo cvičení (priečinok `seminar/`)

**Pravidlá obhajoby (cvičenie 1):**
- Slajd 2: pri odovzdaní overujú technické a odborné vedomosti. Ak študent nepreukáže, že zadanie robil sám, dostane 0 bodov.
- Slajd 4: „Hodnotíme na základe postupu a odôvodnení, nie úspešností.“ Odovzdáva sa .zip, v ňom kód spojený do jedného .py súboru a dokumentácia, ktorá „zdôvodňuje rozhodnutia“.

**Ktoré cvičenie patrí ku ktorému súboru:**

| Súbor | Cvičenie a slajdy |
|---|---|
| `01_preprocessing` | cv. 2, slajdy 3 až 9; cv. 6, slajd 5 (štandardizácia pred PCA); cv. 7, slajd 2 (strom netreba normalizovať) |
| `02_models` | cv. 7: strom a orezávanie (slajdy 2 až 4), bagging a náhodný les (6 až 8), SVM, C, gamma a jadrá (15 až 22), SVR s ε-trubicou (24). MSE: cv. 3, slajd 7 a cv. 4, slajd 16 |
| `03_dim_reduction` | cv. 6: PCA (slajdy 3 až 8), t-SNE sa nedá použiť na nové dáta (12), 3D graf zhlukov (18) |
| `04_feature_selection` | cv. 6: korelačná matica (6), percento variancie (8); cv. 3, slajd 17 („menej príznakov“ proti pretrénovaniu) |
| `05_eda` | cv. 2, slajd 9 |
| `06_clustering` | cv. 6: zhlukovanie a K-means (16 až 24), profil zhlukov (19), vzdialenosti (20) |
| `07_neural_network` | cv. 3: pri regresii jeden výstupný neurón (6), early stopping (13), lineárna aktivácia na výstupe (15), pretrénovanie (16, 17); cv. 4: diagnostika (15) a postup s MSE a train/val/test (16) |

Na slajdoch **nie je**: RMSE, R², grafy reziduálov, `feature_importances_`, silueta, `ccp_alpha` (len všeobecne „post-pruning“). To máme zo zadania a z dokumentácie sklearn.
