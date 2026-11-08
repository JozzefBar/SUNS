# feature_selection.py: výber príznakov

**Bod zadania:** vybrať podmnožinu príznakov a najúspešnejší model z prvej časti natrénovať znova. Tromi spôsobmi, každý za 1 b:
- (a) podľa korelačnej matice,
- (b) podľa dôležitosti z ensemble modelu,
- (c) podľa variancie pomocou PCA. Zvoliť hodnotu variancie, nie počet príznakov.

Potom porovnať s pôvodným modelom cez MSE/RMSE, R² a reziduály.

**Dokumentácia:** sekcia 4 (obr. 10–12, tab. 8).
**Grafy:** `correlation_matrix.png`, `pca_variance.png`, `residuals_selection.png`.

Najlepší model z časti 2 je **SVR, RBF, C = 100** (`BEST_MODEL`, riadok 12). Na každej zmenšenej množine sa natrénuje znova s tým istým nastavením (riadok 124).

---

## Prehľad

| Čo | Riadky | Načo |
|---|---|---|
| konštanty | 12–16 | najlepší model a 4 prahy výberu |
| `select_by_correlation` | 19–31 | (a) výber podľa korelácie s `co`, aj verzia bez silno korelovaných dvojíc |
| `plot_correlation` | 34–40 | heatmapa korelačnej matice |
| `select_by_importance` | 43–51 | (b) výber podľa kumulatívnej dôležitosti z lesa |
| `plot_pca_variance` | 54–69 | (c) graf kumulatívnej variancie PCA |
| `plot_residuals_comparison` | 72–89 | reziduály všetkých variantov v jednom obrázku |
| `__main__` | 92–131 | výbery, 5 variantov, tréning SVR, tabuľka |

---

## Konštanty (riadky 12–16) a prečo také hodnoty

| Konštanta | Hodnota | Prečo |
|---|---|---|
| `MIN_TARGET_CORR` | 0,3 | korelácia pod 0,3 sa bežne berie ako slabý vzťah. Medzi `hour` (0,35) a ďalším stĺpcom (`season_summer`, 0,15) je veľká medzera, takže hranica nič „nereže napoly“ |
| `MAX_MUTUAL_CORR` | 0,85 | dva príznaky s vyššou vzájomnou koreláciou nesú skoro to isté. Zachytí trojicu `sensor_co`, `sensor_nmhc`, `sensor_o3` (0,88 až 0,90) |
| `IMPORTANCE_SHARE` | 0,95 | ponechať príznaky, ktoré spolu dajú 95 % dôležitosti, a vyhodiť „chvost“, ktorý takmer nič nerobí |
| `PCA_VARIANCE` | 0,95 | zadanie chce **percento variancie**, nie počet komponentov. 95 % je bežná voľba, stratí sa len 5 % rozptylu |

---

## (a) Korelačná matica (`select_by_correlation`, 19–31)

**Ľudsky:** korelácia hovorí, ako silno sa dva stĺpce lineárne „hýbu spolu“. +1 = presne spolu, −1 = presne opačne, 0 = žiadny lineárny vzťah. Beriem príznaky, ktoré sa hýbu s `co`, a z dvojíc, ktoré hovoria to isté, nechám len jeden.

**Technicky:**
1. `X_train_raw.assign(co=y_train).corr()` (riadok 21): Pearsonova korelačná matica 15 × 15 (14 vstupov + `co`), **len z trénovacích dát**.
2. `target` (22): absolútna korelácia každého vstupu s `co`, zoradená zostupne.
3. `selected` (24): príznaky s |r| ≥ 0,3. **Výsledok:** `sensor_nmhc`, `sensor_co`, `sensor_o3`, `sensor_nox`, `sensor_no2`, `hour`, teda 6 príznakov.
4. `without_pairs` (26–29): hladový výber. Prechádzam `selected` od najsilnejšieho k slabšiemu a príznak pridám, len ak s **každým už vybraným** koreluje najviac 0,85. Najprv sa vyberie `sensor_nmhc` (0,91). `sensor_co` (0,89 so `sensor_nmhc`) a `sensor_o3` (0,88) vypadnú. **Výsledok:** `sensor_nmhc`, `sensor_nox`, `sensor_no2`, `hour`, teda 4 príznaky.

**Prečo absolútna hodnota:** `sensor_nox` má −0,70, záporný vzťah je pre model rovnako užitočný ako kladný.

**Prečo len z train:** aj výber príznakov je „učenie z dát“. Keby sa korelácie počítali aj z testu, test by ovplyvnil, čo model dostane.

**Heatmapa** (`plot_correlation`, 34–40): `sns.heatmap` s hodnotami v políčkach, `coolwarm` (červená +, modrá −), rozsah −1 až 1.

---

## (b) Dôležitosť z náhodného lesa (`select_by_importance`, 43–51)

1. Natrénuje **ten istý les ako najlepší v časti 2** (100 stromov, `max_features="sqrt"`, `random_state=0`) na škálovaných train dátach.
2. Zoradí `feature_importances_` zostupne a spočíta kumulatívny súčet (`cumsum`).
3. `count = (cumulative < 0.95).sum() + 1` (riadok 50): koľko príznakov je pod 95 %, plus jeden, ktorý hranicu prekročí.

**Kumulatívne:** `sensor_nmhc` 0,273 → +`sensor_co` 0,476 → +`sensor_o3` 0,652 → +`sensor_nox` 0,782 → +`sensor_no2` 0,869 → +`hour` 0,927 → +`temperature` 0,946 → **+`month` 0,963**.

**Výsledok:** 8 príznakov (5 senzorov, hodina, teplota, mesiac). Vypadla vlhkosť, deň v týždni a 4 stĺpce obdobia.

---

## (c) PCA podľa variancie (riadky 106–109, `plot_pca_variance` 54–69)

- `PCA(n_components=0.95)` (riadok 108): keď je `n_components` desatinné číslo medzi 0 a 1, sklearn ho berie ako **podiel variancie** a sám zvolí najmenší počet komponentov, ktorý ho dosiahne. Presne to zadanie chce („zvoľte si hodnotu variancie, nie počet“).
- PCA sa učí na **škálovaných train dátach** a test sa len transformuje.
- **Výsledok:** 7 komponentov vysvetlí 92,5 %, 8 komponentov 95,3 %, takže **8 komponentov**.
- Graf `pca_variance.png`: kumulatívna variancia podľa počtu komponentov, červená čiara na 95 % a sivá na 8 komponentoch. Graf počíta PCA so všetkými 14 komponentmi (`PCA()`), aby bola vidieť celá krivka.

**Rozdiel oproti (a) a (b):** PCA nevyhadzuje stĺpce. Vytvorí 8 nových „stĺpcov“, z ktorých každý je kombináciou všetkých 14 pôvodných.

---

## Porovnanie (`__main__`, 111–131)

**5 variantov** (`variants`, riadky 112–119). Každý dostane vlastný scaler naučený na train. StandardScaler škáluje každý stĺpec zvlášť, takže výsledok je rovnaký, ako keby sa stĺpce vyberali až po škálovaní. Len to v kóde vychádza jednoduchšie.

| Množina | Vstupov | RMSE train | R² train | RMSE test | R² test | test reziduál < −1,5 |
|---|---|---|---|---|---|---|
| všetky príznaky | 14 | 0,241 | 0,972 | 0,302 | **0,956** | 1 |
| korelácia s `co` | 6 | 0,373 | 0,933 | 0,388 | 0,928 | 10 |
| korelácia, bez dvojíc | 4 | 0,421 | 0,914 | 0,437 | 0,908 | 10 |
| dôležitosť z lesa | 8 | 0,313 | 0,953 | 0,362 | 0,937 | 11 |
| PCA 95 % | 8 | 0,322 | 0,950 | 0,345 | 0,943 | 2 |

**Čo si z toho zapamätať:**
- **Žiadna zmenšená množina neprekonala všetky príznaky.** Vstupov je len 14 a SVR sa na nich trénuje pár sekúnd, takže zmenšenie tu nič neprinieslo.
- **Korelácia dopadla najhoršie z troch metód.** Hodnotí každý príznak **zvlášť** a len **lineárny** vzťah s `co`. Teplota a vlhkosť s `co` priamo skoro nekorelujú (0,04 a 0,03), no SVR ich vie využiť **spolu so senzormi**. Chemické senzory reagujú aj na teplotu a vlhkosť (EDA bod 5: `sensor_no2` a teplota 0,57), takže model ich môže použiť na „korekciu“ odozvy.
- **Dôležitosť z lesa** ponechala aj teplotu a mesiac, preto je lepšia než korelácia (0,937 vs 0,928).
- **Vyradenie `sensor_co` a `sensor_o3` uškodilo** (0,928 → 0,908), hoci so `sensor_nmhc` korelujú 0,89 a 0,88. Nesú aj informáciu, ktorú `sensor_nmhc` nemá.
- **PCA vyšla najlepšie (0,943).** Nevyhadzuje celé stĺpce, každá komponenta je kombinácia všetkých 14 vstupov a vypadnú len smery s najmenším rozptylom.
- **Reziduály** (obr. 12): všetky majú lievik ako v časti 2, zmenšené množiny sú viac rozhodené. Pri korelácii a dôležitosti je na teste 10 a 11 hodín, kde model predpovedal o viac než 1,5 mg/m³ **viac**, než bolo skutočné CO. Pri všetkých príznakoch je taká hodina 1, pri PCA 2.
- **Ročné obdobia** vyradila korelácia aj dôležitosť, ako sa predpokladalo v docs 1.4.

**`plot_residuals_comparison` (72–89):** mriežka 2 × 4, hore train a dole test, stĺpce sú varianty. Variant „bez dvojíc“ je vynechaný (riadok 128), aby obrázok nebol príliš široký. V tabuľke je.

---

## Otázky a odpovede

**Prečo prah 0,3?** Pod 0,3 je korelácia slabá a medzi hodinou (0,35) a ďalším stĺpcom (0,15) je veľká medzera.

**Prečo ste z korelovaných dvojíc nechali ten s vyššou koreláciou s CO?** Oba nesú podobnú informáciu, tak nechám ten, ktorý s výstupom súvisí viac. Výsledok ukázal, že ani to nepomohlo.

**Čo znamená `n_components=0.95`?** Sklearn vyberie najmenší počet komponentov, ktorý vysvetlí aspoň 95 % rozptylu. U nás 8.

**Prečo výber príznakov nezlepšil model?** Príznakov je málo a aj tie „slabé“ model využíva v kombinácii s inými. Korelácia vidí len lineárny vzťah jedného stĺpca s výstupom.

**Ktorú metódu by ste použili, keby bolo treba vstupy zmenšiť?** PCA, výsledok sa zhoršil najmenej.
