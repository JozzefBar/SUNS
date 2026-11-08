# models.py: strom, náhodný les, SVR a vyhodnotenie

**Body zadania:**
- rozhodovací strom 0,5 b a jeho vizualizácia 0,5 b,
- ensemble 0,5 b a dôležitosť príznakov 0,5 b,
- SVM 1 b,
- vyhodnotenie MSE/RMSE/R², reziduály a porovnanie modelov 1 b.

**Dokumentácia:** sekcia 2 (tab. 3–6, obr. 2–7).
**Grafy:** `tree_depth3.png`, `forest_importance.png`, `residuals_tree.png`, `residuals_forest.png`, `residuals_svr.png`, `model_comparison.png`.

---

## Prehľad

| Čo | Riadky | Načo |
|---|---|---|
| `TREE_EXPERIMENTS` | 13–28 | 12 nastavení stromu |
| `FOREST_EXPERIMENTS` | 30–40 | 8 nastavení lesa |
| `SVR_EXPERIMENTS` | 42–56 | 12 nastavení SVR |
| `evaluate` | 59–66 | MSE, RMSE, R² na train aj test |
| `run_experiments` | 69–81 | natrénuje všetky nastavenia, vypíše tabuľku a vráti najlepšie |
| `residual_summary` | 84–94 | čísla k rozboru reziduálov (pre text dokumentácie) |
| `plot_residuals` | 97–116 | graf reziduálov 2 × 2 |
| `plot_small_tree` | 119–132 | strom hĺbky 3 na obrázok |
| `plot_importance` | 135–145 | graf dôležitosti z lesa |
| `plot_comparison` | 148–161 | stĺpcový graf R² a RMSE troch modelov |
| `__main__` | 164–202 | celý postup |

**Ako sú experimenty zapísané:** slovník `popis → model`. Kľúč je text, ktorý sa objaví v tabuľke, hodnota je nenatrénovaný model. Nevypísané parametre sú predvolené. Pridať experiment = pridať jeden riadok.

Všetky modely majú `random_state=0`. Les má navyše `n_jobs=-1`, teda trénuje na všetkých jadrách procesora.

---

## `evaluate` (59–66) a `run_experiments` (69–81)

```python
for name, X, y in [("train", ...), ("test", ...)]:
    prediction = model.predict(X)
    result[f"MSE {name}"] = mean_squared_error(y, prediction)
    result[f"RMSE {name}"] = result[f"MSE {name}"] ** 0.5
    result[f"R2 {name}"] = r2_score(y, prediction)
```

- `evaluate` vráti slovník so 6 číslami: MSE, RMSE a R² pre train aj test. Zadanie chce vyhodnotenie na oboch množinách. Rozdiel train vs test ukazuje pretrénovanie.
- `run_experiments` pre každé nastavenie zavolá `fit`, odmeria čas, zavolá `evaluate` a výsledky dá do tabuľky (`pd.DataFrame`).
- **Výber najlepšieho:** `table["R2 test"].idxmax()`, riadok 79. Validačnú množinu zadanie nechce, tak sa vyberá podľa testu, rovnako ako v zadaní 1.
- `evaluate` používa aj `feature_selection.py` a `neural_network.py`. Sieť má na to obal `NetworkModel` s metódou `predict`.

**Porovnávací model** (`__main__`, riadky 169–172): vždy predpovie priemer trénovacieho `co`. Má R² 0,000 a RMSE 1,443 mg/m³. Každý model sa s ním dá porovnať.

---

## 1. Rozhodovací strom (`TREE_EXPERIMENTS`, 13–28)

**Ľudsky:** strom sa pýta otázky typu „je `sensor_nmhc` ≤ 1 122,5?“, delí hodiny na menšie a menšie skupiny a v každom liste povie priemerné CO hodín, ktoré tam spadli.

**Technicky (`DecisionTreeRegressor`):**
- V každom uzle skúsi všetky stĺpce a prahy a vyberie delenie, ktoré najviac zníži súčet štvorcov chýb (kritérium `squared_error`). Ide o rovnaký princíp ako pri MSE.
- Je to hladový (greedy) algoritmus: v každom kroku berie najlepšie delenie a nepozerá, čo bude ďalej (slajd cvičenia 7).
- Predikcia = priemer `y` trénovacích hodín v liste. Preto strom nikdy nepredpovie hodnotu mimo rozsahu trénovacích dát a nikdy nepredpovie záporné CO.

**Experimenty a prečo** (všetko podľa slajdu „pruning“ z cvičenia 7):

| Nastavenie | Čo robí | Hĺbka / listov | R² train | R² test |
|---|---|---|---|---|
| bez obmedzenia | rastie, kým listy nie sú čisté | 25 / 4 148 | 1,000 | 0,861 |
| `max_depth` 3, 5, 8, 10, 15 | pre-pruning: max. počet otázok za sebou | 3/8 … 15/3 035 | 0,849 … 0,998 | 0,856 … 0,900 |
| `min_samples_leaf` 10, 20, 50 | pre-pruning: list musí mať aspoň N hodín | 16/451, **12/225**, 9/86 | 0,946, **0,928**, 0,903 | 0,903, **0,908**, 0,894 |
| `min_impurity_decrease` 0,001 | pre-pruning: deliť len ak to zníži chybu aspoň o 0,001 (slajd: „min. IG“) | 8 / 49 | 0,916 | 0,901 |
| `ccp_alpha` 0,001, 0,01 | post-pruning: najprv celý strom, potom odrezať slabé vetvy | 9/52, 5/10 | 0,917, 0,859 | 0,901, 0,865 |

Hĺbku a počet listov vypisujú riadky 176–177 (`get_depth()`, `get_n_leaves()`).

**Čo si z toho zapamätať:**
- **Strom bez obmedzenia** má na train R² = 1 a nulovú chybu, trénovacie dáta si zapamätal. Na teste má 0,861. Učebnicové pretrénovanie.
- **Hĺbka:** pri 3 a 5 sú train a test skoro rovnaké. Od hĺbky 10 train rastie a test klesá.
- **Najlepší je `min_samples_leaf = 20`.** Strom môže ísť hlboko tam, kde je veľa dát, ale list s aspoň 20 hodinami ho nenechá „naučiť sa“ jednotlivé hodiny. Je to pružnejšie než jedna pevná hĺbka pre celý strom.
- **`ccp_alpha` (cost complexity pruning):**
  - Ľudsky: strom „platí“ za každý list a vetva, ktorá chybu zníži menej, než stojí, sa odreže.
  - Technicky sa minimalizuje R(T) + α · |listy|.
  - S α = 0,001 vyšiel strom s 52 listami, teda 4× menší než najlepší, a na teste horší len o 0,007.
- Slajd hovorí, že post-pruning sa vyhodnocuje na validačných dátach. Tu sa α vyberá ako ostatné parametre, podľa testu.

### Malý strom na obrázok (`plot_small_tree`, 119–132)

- Zadanie: ak je strom veľký, natrénovať menší, aj keď bude horší, a vedieť ho analyzovať.
- Najlepší strom má 225 listov, to sa nedá nakresliť. Preto `max_depth=3`, teda 8 listov.
- **Trénuje sa na neškálovaných dátach** (`X_train_raw`), aby prahy boli v pôvodných jednotkách senzora (napr. 722,5 a nie −0,84, čo je tá istá hranica po štandardizácii). Škálovanie nemení poradie hodnôt, takže delenia sú rovnaké a R² je rovnaké ako na škálovaných dátach: 0,849 train, 0,856 test.
- `plot_tree(..., impurity=False, precision=2)`:
  - `value` = priemerné CO v uzle,
  - `samples` = počet trénovacích hodín,
  - `impurity` (MSE v uzle) som skryl, aby bol obrázok čitateľný.
- **Analýza:**
  - Všetkých 7 delení je podľa `sensor_nmhc`. Má s `co` najvyššiu koreláciu (0,92), takže vyhral každé delenie.
  - Strom rozdelil senzor na 8 intervalov: od 0,76 mg/m³ (≤ 722,5) po 7,05 mg/m³ (> 1 584,5).
  - Najnižší list má 1 309 hodín, najvyšší len 88.
  - Malý strom je na teste len o 0,05 horší než najlepší strom, takže väčšinu práce spraví jeden senzor.

---

## 2. Náhodný les (`FOREST_EXPERIMENTS`, 30–40)

**Ľudsky:** veľa stromov, každý trochu iný. Každý sa mýli inak, a keď ich predpovede spriemerujeme, chyby sa čiastočne vyrušia.

**Technicky (`RandomForestRegressor`, bagging zo slajdu cvičenia 7):**
- Každý strom sa učí na **bootstrap vzorke**: náhodný výber riadkov s opakovaním, rovnako veľký ako train.
- Pri každom delení strom vyberá len z **náhodnej podmnožiny stĺpcov** (`max_features`). To robí stromy navzájom nezávislejšie.
- Pri regresii sa predpovede **spriemerujú**. Pri klasifikácii by „hlasovali“, odtiaľ „hlasovania“ v názve zadania.
- Stromy rastú bez obmedzenia (každý je pretrénovaný), priemer znižuje varianciu.

**Experimenty:**

| Nastavenie | Prečo | R² train | R² test |
|---|---|---|---|
| 50 / 100 / 300 stromov | vplyv počtu stromov | 0,990 | 0,935 |
| `max_features = sqrt` | strom pri delení vidí len 3 zo 14 stĺpcov | 0,990 | **0,939** |
| `max_features = 0.5` | polovica stĺpcov (7) | 0,990 | 0,936 |
| `min_samples_leaf = 5` | menej pretrénované stromy | 0,965 | 0,933 |
| `max_depth = 10` | to isté cez hĺbku | 0,974 | 0,932 |
| `criterion = absolute_error` | kritérium zo slajdu, absolútna chyba namiesto štvorca | 0,989 | 0,932 |

**Čo si z toho zapamätať:**
- **Počet stromov takmer nevplýva.** Od 50 je výsledok stabilný, viac stromov len predĺži trénovanie.
- **`sqrt` pomohol.**
  - Pri regresii je predvolene `max_features = 1.0`, teda všetkých 14 stĺpcov. Každý strom potom začína tým istým delením podľa `sensor_nmhc` a stromy sú si veľmi podobné.
  - So `sqrt` (√14 ≈ 3,7, sklearn zaokrúhli nadol na 3) strom často `sensor_nmhc` nemá k dispozícii a musí použiť iný stĺpec. Stromy sú rôznorodejšie a priemer presnejší.
- **Obmedzenie listu alebo hĺbky** zmenšilo rozdiel train/test, ale test sa mierne zhoršil. Les si s pretrénovaním jednotlivých stromov poradí sám priemerovaním.
- **`absolute_error`** menej reaguje na extrémne hodnoty, ale nepomohol a trénovanie bolo asi 4× pomalšie.
- **Les vs strom:** les má väčší rozdiel train/test (0,990 vs 0,939), no na teste je o 0,03 lepší než najlepší strom.

### Dôležitosť príznakov (`plot_importance`, 135–145)

- `feature_importances_` = pri každom stĺpci súčet toho, o koľko delenia podľa neho znížili chybu (MSE), vo všetkých stromoch, normované na súčet 1.
- Ide o tzv. mean decrease in impurity.
- Zadanie: ak je príznakov veľa, zredukovať na najdôležitejšie. Máme len 14, preto sú v grafe všetky.
- **Výsledok** (najlepší les, `sqrt`):

| Príznak | Dôležitosť |
|---|---|
| `sensor_nmhc` | 0,273 |
| `sensor_co` | 0,203 |
| `sensor_o3` | 0,175 |
| `sensor_nox` | 0,131 |
| `sensor_no2` | 0,087 |
| `hour` | 0,057 |
| teplota, mesiac, vlhkosť, deň v týždni | po 0,01 až 0,02 |
| 4 stĺpce obdobia | spolu 0,010 |

- **Pozor pri výklade:** senzory spolu silno korelujú (0,8 až 0,9), dôležitosť sa medzi ne delí, takže ich vzájomné poradie nie je presné. Ročné obdobie má skoro nulu, lebo tú istú informáciu nesie mesiac.

---

## 3. SVR (`SVR_EXPERIMENTS`, 42–56)

**Ľudsky:**
- Model hľadá čo najhladšiu funkciu, okolo ktorej je „trubica“ široká ±epsilon.
- Body vnútri trubice sa nepočítajú ako chyba. Body mimo nej sa trestajú a parameter C hovorí, ako veľmi.
- Jadro (kernel) dovolí, aby funkcia nebola len priamka.

**Technicky:**
- **Epsilon-insensitive loss:** chyba = max(0, |y − ŷ| − ε). Predvolené ε = 0,1 mg/m³.
- **C:** váha trestu za chyby mimo trubice.
  - Malé C: hladšia funkcia, viac chýb na train.
  - Veľké C: funkcia sa ohne k bodom, hrozí pretrénovanie.
  - Slajd: „Vysoká hodnota C = malá hranica, menej chýb“.
- **Jadro RBF:** podobnosť dvoch bodov = exp(−γ · ‖x − x′‖²).
  - γ určuje, ako ďaleko „dosiahne“ jeden trénovací bod.
  - Malé γ: široký dosah, hladká funkcia. Veľké γ: úzky dosah, funkcia sa prispôsobí jednotlivým bodom.
  - Predvolené `gamma="scale"` = 1 / (počet stĺpcov × rozptyl X) = 1/14 ≈ 0,071, lebo po štandardizácii je rozptyl 1.
- **Podporné vektory:** body na okraji trubice alebo mimo nej. Len tie určujú výslednú funkciu.
- SVR počíta vzdialenosti medzi bodmi, preto **musí** dostať škálované dáta.

**Experimenty a prečo** (hyperparametre zo slajdov: kernel, C, gamma, stupeň):

| Nastavenie | Prečo | R² train | R² test |
|---|---|---|---|
| lineárne jadro, C = 1 | je vzťah lineárny? | 0,886 | 0,905 |
| RBF, C = 0,1 / 1 / 10 / 100 / 300 | hľadanie C | 0,899 → 0,978 | 0,906 → **0,956** (C = 100) → 0,953 |
| RBF, C = 10, ε = 0,3 | širšia trubica | 0,955 | 0,949 |
| RBF, C = 10, γ = 0,01 | širší dosah bodu | 0,925 | 0,934 |
| RBF, C = 10, γ = 0,5 | užší dosah bodu | 0,994 | 0,938 |
| poly, stupeň 2, C = 10 | polynomiálne jadro | 0,575 | **0,615** |
| poly, stupeň 3, C = 10 | vyšší stupeň | 0,939 | 0,944 |
| poly, stupeň 2, C = 10, `coef0 = 1` | oprava stupňa 2 | 0,920 | 0,932 |

**Čo si z toho zapamätať:**
- **Lineárne 0,905 vs RBF 0,942 pri rovnakom C = 1:** závislosť `co` od vstupov nie je celkom lineárna.
- **C:**
  - Od 0,1 po 100 sa zlepšuje train aj test.
  - Pri C = 100 je test najlepší (0,956), oproti C = 10 len o 0,003, ale trénovanie trvá 4,8 s namiesto 0,7 s.
  - Pri C = 300 train ešte stúpol (0,978), test klesol (0,953) a trénovanie trvalo 16 s. To je začiatok pretrénovania, takže C = 100 nie je na okraji skúšaného rozsahu.
- **γ = 0,5:** pretrénovanie (train 0,994, test 0,938). **γ = 0,01:** príliš hladké, horšie na oboch množinách.
- **ε = 0,3:** širšia trubica ignoruje viac chýb, výsledok mierne horší.

### Prečo zlyhalo polynomiálne jadro stupňa 2 (toto sa učiteľ pravdepodobne opýta)

- Polynomiálne jadro je K(x, x′) = (γ · x·x′ + coef0)^stupeň. Predvolené `coef0 = 0`.
- Pri stupni 2 a coef0 = 0 je to (γ · x·x′)². Model potom pozná len **súčiny dvojíc vstupov** (x₁·x₁, x₁·x₂, …) a nemá lineárne členy.
- Keď všetky vstupy otočím na −x, súčin dvoch záporných čísel je kladný, teda **f(x) = f(−x)**.
- Po štandardizácii má každý stĺpec priemer 0. Hodina so senzormi vysoko **nad** priemerom tak dostane rovnakú predpoveď ako hodina so senzormi rovnako ďaleko **pod** priemerom. Model nevie rozlíšiť vysoké CO od nízkeho, preto R² len 0,615.
- **Overenie:** s `coef0 = 1` je (γ · x·x′ + 1)², po roznásobení tam pribudnú aj lineárne členy. R² stúplo na 0,932.
- **Stupeň 3** má nepárne členy (x³) aj s coef0 = 0, preto funguje (0,944).

---

## 4. Porovnanie a reziduály (`__main__` 191–202, `plot_residuals`, `residual_summary`)

### Graf reziduálov (`plot_residuals`, 97–116)

Mriežka 2 × 2: hore train, dole test.
- **Vľavo:** reziduál (y − ŷ) podľa predpovede, červená čiara na nule.
- **Vpravo:** histogram reziduálov a v nadpise RMSE.

`sharex="col"` a `sharey` dávajú train aj test na rovnaké osi, aby sa dali porovnať pohľadom.

### Výsledky (tab. 6)

| Model | MSE train | RMSE train | R² train | MSE test | RMSE test | R² test |
|---|---|---|---|---|---|---|
| strom, `min_samples_leaf = 20` | 0,149 | 0,386 | 0,928 | 0,190 | 0,436 | 0,908 |
| les, 100 stromov, `sqrt` | 0,020 | 0,142 | 0,990 | 0,127 | 0,356 | 0,939 |
| **SVR, RBF, C = 100** | 0,058 | 0,241 | 0,972 | 0,091 | 0,302 | **0,956** |

Podmienky zadania: každý model má kladné R² a najlepší aspoň 0,7. Splnené s rezervou.

### Čo je v reziduáloch (čísla vypisuje `residual_summary` a riadky 186–189)

- **Priemer reziduálov na teste je skoro 0** (−0,004 strom, −0,019 les, −0,007 SVR). Žiadny model systematicky nenadhodnocuje ani nepodhodnocuje.
- **Chyby nad 1 mg/m³ na teste:** 64 strom, 36 les, 25 SVR.
- **Lievik:** čím vyššia predpoveď, tým väčší rozptyl chýb. Pri SVR je RMSE 0,221 pri predpovediach pod 2 mg/m³ a 0,509 nad 4 mg/m³. Nízkych hodnôt je v dátach najviac, modely ich vedia najlepšie.
- **Vysoké CO sa podhodnocuje:** pri 60 testovacích hodinách so skutočným CO nad 5 je priemerný reziduál kladný (0,40 strom, 0,34 les, 0,21 SVR). SVR podhodnocuje najmenej.
- **Strom:** reziduály tvoria zvislé pásy, lebo všetky hodiny v jednom liste dostanú tú istú predpoveď.
- **Les:** na train sú reziduály oveľa užšie než na teste, čo je to isté pretrénovanie, aké ukazuje RMSE (0,142 vs 0,356).
- **SVR, histogram train:** dva vysoké stĺpce tesne vedľa nuly. Je to trubica ε = 0,1:
  - 65 % trénovacích reziduálov je v trubici,
  - asi štvrtina presne na jej okraji. To sú podporné vektory, ktoré optimalizácia „pritlačí“ na hranicu.
  - Na teste tento tvar nie je.
- **SVR** predpovedá pri 2 testovacích hodinách zápornú koncentráciu (najmenej −0,19 mg/m³). Strom ani les to nedokážu, lebo predpovedajú priemery trénovacích hodnôt.

---

## Otázky a odpovede

**Prečo ste vybrali náhodný les ako ensemble?** Stavia na stromoch z prvej časti, je to bagging zo slajdov a dá priamo dôležitosť príznakov, ktorú zadanie chce.

**Prečo je les pretrénovaný (train 0,99) a aj tak lepší?** Pretrénovaný je každý strom, ale každý inak (iné riadky, iné stĺpce), a priemer chyby čiastočne vyruší. Test 0,939 je lepší než najlepší strom.

**Čo je pre-pruning a post-pruning?** Pre-pruning zastaví rast (hĺbka, min. hodín v liste, min. zníženie chyby). Post-pruning nechá strom narásť a potom odreže vetvy, ktoré veľmi nepomáhajú (`ccp_alpha`).

**Čo robí C a gamma?** C: ako veľmi trestať chyby mimo trubice. Gamma: ako ďaleko siaha vplyv jedného bodu pri RBF. Veľké hodnoty oboch vedú k pretrénovaniu.

**Prečo SVR potrebuje škálovanie a strom nie?** SVR počíta vzdialenosti, strom porovnáva s prahom a poradie hodnôt sa škálovaním nemení.

**Čo znamená lievik v reziduáloch?** Chyba rastie s predpovedanou hodnotou. Vysokých koncentrácií je málo a sú premenlivejšie.

**Prečo nie graf y vs ŷ?** Zadanie chce reziduály, lebo v nich je vidieť vzor chýb (lievik, posun pri vysokých hodnotách).
