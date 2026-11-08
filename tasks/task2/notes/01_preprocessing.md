# preprocessing.py: príprava dát

**Bod zadania:** načítať dáta, odstrániť identifikátory, null hodnoty, duplikáty a outliery a vhodne zakódovať text (1 b). Potom rozdeliť na train/test a X/y a normalizovať bez výstupu.
**Dokumentácia:** sekcia 1.
**Graf:** `plots/outliers_sorted.png` (obr. 1).
**Cvičenie:** 2, Príprava dát a ANN ako blackbox (`seminar/Cvicenie_2_prezentacia.pdf`), slajdy 3 až 9.

Príklady označené „vymyslené dáta“ som naozaj spustil, výstupy sú skopírované.

Tento súbor je základ. Všetky ostatné skripty z neho berú `prepare_data`, `split_data`, `scale`, `PLOTS_DIR` a `add_title`, takže všetky modely dostanú rovnaké dáta.

---

## Prehľad

| Čo | Riadky | Načo |
|---|---|---|
| konštanty `TASK_DIR`, `PLOTS_DIR`, `MEASUREMENTS`, `MAX_TEMPERATURE` | 8–15 | cesty, zoznam 7 meraní, hranica teploty 40 °C |
| `add_title` | 18–23 | jednotný nadpis a podnadpis grafov |
| `load_data` | 26–27 | načíta CSV |
| `remove_outliers` | 30–34 | duplikáty a teplota nad 40 °C |
| `handle_missing` | 37–41 | zmaže `instant`, `date` a riadky s NaN |
| `encode` | 44–46 | one-hot pre `season` |
| `prepare_data` | 49–50 | celé čistenie naraz |
| `split_data` | 53–58 | train/test 80/20, potom X/y |
| `scale` | 61–64 | StandardScaler naučený len na train |
| `explore_data` | 67–130 | kontrolné výpisy a graf, podľa ktorých som sa rozhodoval |
| `__main__` | 133–143 | spustí kontrolu a overí rozdelenie a škálovanie |

Poradie volania: `load_data` → `remove_outliers` → `handle_missing` → `encode` (spolu `prepare_data`) → `split_data` → `scale`.

---

## Čo musia dáta spĺňať (cvičenie 2, slajd 3)

Ľudsky: model je ako kuchár. Z pokazených surovín dobré jedlo neuvarí. Slajd 3 je zoznam, čo musia suroviny spĺňať.

**Principiálne:**

| Požiadavka zo slajdu | U nás |
|---|---|
| Robustné (čím viac dát, tým lepší model) | 9 507 riadkov, po čistení 7 297 (76,8 %) na 14 vstupov |
| Konzistentné z rovnakého zdroja | jeden súbor z AIS, rovnaké jednotky (°C, %, mg/m³) |
| Dostupné aj počas testovacieho módu | vstupy sú lacné senzory, počasie a čas, to všetko je k dispozícii aj pri predpovedi |
| Správne bez chybných záznamov a outlierov | 150 duplikátov a 59 hodín nad 40 °C, rieši `remove_outliers` |
| Reprezentatívne problému | marec 2004 až apríl 2005, všetky ročné obdobia a všetky hodiny dňa |
| S prediktívnou silou | korelácia s `co` (celé vyčistené dáta): sensor_nmhc 0,92, sensor_co 0,88, sensor_o3 0,85, sensor_nox −0,70 |

**Prakticky** (druhý stĺpec slajdu) a ktorá funkcia to zabezpečí:
- neprázdne: `dropna` v `handle_missing`,
- číselné: `handle_missing` zmaže `date`, `encode` zmení `season` na stĺpce 0/1,
- v rovnakom rozsahu: `scale`.

Na reálnych dátach to kontroluje `explore_data`: `info()` ukáže typy a počty nenulových hodnôt, `describe()` min a max, na konci je tabuľka chýbajúcich hodnôt.

**Príklad (vymyslené dáta):** tie isté tri kontroly na 5 riadkoch.
```python
df = pd.DataFrame({
    "instant":   [1, 2, 3, 4, 5],
    "season":    ["winter", "winter", "summer", "summer", "autumn"],
    "sensor_co": [1350, 1210, 890, None, 1020],
    "humidity":  [72.5, 68.0, 31.2, 35.9, 55.1],
    "co":        [3.1, 2.6, None, 0.9, 1.7],
})
print(df.isna().sum())                      # neprázdne?
print(df.dtypes)                            # číselné?
print(df.describe().loc[["min", "max"]])    # rovnaký rozsah?
```
```
sensor_co    1          season       str         sensor_co  humidity   co
co           1          sensor_co    float64     min  890.0      31.2  0.9
(ostatné 0)             ...                      max 1350.0      72.5  3.1
```
- Chýba jedno `co` a jedno `sensor_co`, to rieši `handle_missing`.
- `season` je text, to rieši `encode`.
- `sensor_co` ide do 1 350 a `co` je okolo 1 až 3, to rieši `scale`.
- `instant` je číslo, ale je to ID, preto ho zmaže `handle_missing`.
- Nová verzia pandas píše pri texte `str`, staršie `object`.

**Bod „dostupné aj počas testovacieho módu“ je najzradnejší.** Prirovnanie: keď sa učíš s výsledkami, ktoré na skúške mať nebudeš, naučíš sa odpisovať, nie počítať. U nás by to bol problém, keby medzi vstupmi bolo niečo, čo vzniká až z `co`. Nie je tam nič také (pozri otázku o `sensor_co` na konci).

---

## `remove_outliers` (riadky 30–34)

```python
df = df.drop_duplicates()                              # 150 riadkov
df = df[~(df["temperature"] > MAX_TEMPERATURE)]        # 59 riadkov
```

**Cvičenie 2, slajd 4 („Kontrola správnosti dát“):** duplikáty, outliery, „somariny sa ťažko modelujú“. Presne to robí táto funkcia.

**Duplikáty.**
- Ľudsky: 150 riadkov je v dátach dvakrát úplne rovnakých, aj s rovnakým `instant`. Tá istá hodina sa nemá počítať dvakrát.
- Technicky: `drop_duplicates()` porovnáva celé riadky a nechá prvý výskyt.
- Prečo pred rozdelením: inak by mohla byť tá istá hodina v train aj v teste a model by ju „poznal“.

**Teplota nad 40 °C.**
- Prečo práve 40: popis stĺpcov v PDF uvádza pri teplote „Rozsah hodnôt: −5 až 40 °C“ **bez slova „približne“**. Pri senzoroch je vždy „približne 600 až 2 100“ a podobne. Hranicu pri teplote som preto bral ako pevnú.
- Prečo len horná hranica: najnižšia teplota v dátach je −1,9 °C, pod −5 nie je nič.
- Čo vieme o týchto 59 hodinách (vypisuje `explore_data`, riadky 89–92):
  - 46 z júla, 10 z júna, 2 z augusta a 1 zo septembra,
  - všetky medzi 12. a 18. hodinou,
  - vlhkosť najviac 23,3 %,
  - v zoradených hodnotách nie je skok (obr. 1).
- Argument proti: môžu to byť skutočne horúce popoludnia. Rozhodol som sa podľa popisu stĺpca a je to len 0,6 % riadkov. V dokumentácii je oboje poctivo napísané.
- Prečo `~(x > 40)` a nie `x <= 40`: pri NaN je každé porovnanie `False`. Zápis `x <= 40` by zmazal aj riadky bez teploty, ktoré chcem riešiť zvlášť v `handle_missing` a mať ich v tabuľke odstránených riadkov oddelene.

**Príklad (vymyslené dáta):**
```python
df = pd.DataFrame({"instant": [1, 2, 2, 3, 4],
                   "temperature": [12.0, 41.5, 41.5, None, 25.0],
                   "co": [1.2, 2.0, 2.0, 0.8, 1.5]})
df = df.drop_duplicates()
df[~(df["temperature"] > 40)]
df[df["temperature"] <= 40]
```
```
po drop_duplicates:          ~(t > 40):               t <= 40:
instant  temperature         instant  temperature     instant  temperature
1        12.0                1        12.0            1        12.0
2        41.5                3        NaN             4        25.0
3        NaN                 4        25.0
4        25.0
```
`<= 40` by potichu zmazalo aj riadok bez teploty.

**Prečo sa `co` nečistí.**
- `co` je cieľová premenná a v popise nemá rozsah.
- Hodnoty rastú plynulo do 11,9 bez skoku (obr. 1 vľavo).
- Pravidlo 1,5 × IQR by označilo všetko nad 5,6 mg/m³, teda 215 hodín. To vypisuje `explore_data`, riadky 115–118. Sú to však reálne smogové hodiny, ktoré má model vedieť predpovedať. IQR je navyše stavané na súmerné rozdelenie a `co` je silne zošikmené doprava.

**Senzory a vlhkosť:** všetky hodnoty sú v rozsahoch z popisu (výpis min a max v riadkoch 87–88), nebolo čo mazať.

---

## `handle_missing` (riadky 37–41)

```python
df = df.drop(columns=["instant", "date"])
return df.dropna()
```

**Stĺpec `instant`:** je to len poradové číslo (ID). Model by sa z neho učil nezmysel. Cvičenie 2, slajd 5: „Identifikácie (ani ak sú číselné) a názvy do siete ďalej neposielame.“ Zadanie to chce tiež. Nové dáta by navyše mali čísla `instant`, aké model nikdy nevidel.

**Stĺpec `date`:**
- Má 391 rôznych hodnôt. One-hot by pridal 391 stĺpcov a zadanie výslovne varuje, že stĺpec s veľa unikátnymi hodnotami pridá príliš veľa stĺpcov.
- Informáciu z neho už máme: `explore_data` (riadky 80–83) overí, že `month` aj `weekday` sedia s dátumom v 100 % riadkov.
- Rok som nevyťahoval, dáta pokrývajú len o málo viac než jeden rok (marec 2004 až apríl 2005).

**Chýbajúce hodnoty (`dropna`):**
- 366 riadkov nemá **ani jedno** zo 7 meraní (senzory, teplota, vlhkosť chýbajú vždy naraz). Zostal by v nich len čas a z toho sa CO predpovedať nedá.
- 1 671 riadkov nemá `co`. Cieľ sa nedopĺňa: priemer alebo medián by bol vymyslená hodnota, model by sa na nej učil a testoval by sa na nej.
- 36 riadkov chýba oboje. Spolu sa zmaže 366 + 1 635 = 2 001 riadkov a ostane 7 297 (76,8 %).
- Prečo nie imputácia senzorov: keď chýbajú všetky naraz, nie je z čoho dopĺňať.

**Cvičenie 2, slajd 4** dáva pri chýbajúcich hodnotách tri možnosti:

| Možnosť zo slajdu | U nás |
|---|---|
| nahradiť nulou | nie: senzor nikdy neukáže 0 (rozsah približne 300 až 2 800) a `co = 0` by znamenalo dokonale čistý vzduch |
| predpokladať hodnotu (imputation) | nie: 7 meraní chýba vždy naraz, nie je z čoho dopočítať. Cieľ sa nedopĺňa nikdy |
| ignorovať príznak/vzorku | **áno, vzorku** (riadok). Stĺpec nie: chýbajú celé riadky a `co` je cieľ |

**Príklad (vymyslené dáta):**
```python
df = pd.DataFrame({"sensor_co": [1350, None, 890, 1020],
                   "co": [3.1, 2.6, None, 1.7]})
df.fillna(0); df.fillna(df.mean()); df.dropna()
```
```
fillna(0):          fillna(mean):         dropna():
sensor_co  co       sensor_co  co         sensor_co  co
1350.0     3.1      1350.0     3.10       1350.0     3.1
0.0        2.6      1086.7     2.60       1020.0     1.7
890.0      0.0       890.0     2.47
1020.0     1.7      1020.0     1.70
```
Nula je nezmysel. Priemer (2,47) je vymyslená hodnota a model by sa na nej učil aj testoval.

---

## `encode` (riadky 44–46)

```python
pd.get_dummies(df, columns=["season"], dtype=int)
```

- Ľudsky: z textu „winter / spring / summer / autumn“ sú 4 stĺpce s 0 a 1. Pri každej hodine má jednotku práve jeden z nich.
- Cvičenie 2:
  - slajd 5 ukazuje dve možnosti, Label Encoding a Dummy Encoding (OneHot),
  - slajd 4 dáva pri mapovaní na čísla príklad „good/better/the best“. To sú hodnoty s prirodzeným poradím a tam stačí label encoding.

**Príklad (vymyslené dáta):**
```python
df = pd.DataFrame({"season": ["winter", "spring", "summer", "autumn", "winter"]})
df["season_label"] = df["season"].map({"winter": 0, "spring": 1, "summer": 2, "autumn": 3})
pd.get_dummies(df, columns=["season"], dtype=int)
```
```
   season_label  season_autumn  season_spring  season_summer  season_winter
0             0              0              0              0              1
1             1              0              1              0              0
2             2              0              0              1              0
3             3              1              0              0              0
4             0              0              0              0              1
```
- Prečo one-hot a nie label encoding (0, 1, 2, 3): ročné obdobia nemajú poradie na číselnej osi. Po jeseni prichádza znova zima, takže čísla 0 až 3 by modelu tvrdili, že zima a jeseň sú „najďalej“ od seba.
- Prečo nie one-hot aj pre `month`, `hour` a `weekday`: pribudlo by 12 + 24 + 7 = 43 stĺpcov a zadanie hovorí, že tieto modely pracujú s veľa stĺpcami ťažšie. Strom si číslo rozdelí prahom (napr. `hour ≤ 6`). Nevýhoda: hodina 23 a 0 sú číselne ďaleko, hoci idú po sebe. V dokumentácii je to spomenuté.
- `season` je úplne daný mesiacom (crosstab v `explore_data`, riadok 84), takže nesie skoro nulovú novú informáciu. Nechal som ho tam a výber príznakov v časti 4 ho potom naozaj vyradil.
- K téme „kamarát dostal strhnuté body za one-hot“: problém je one-hot na stĺpec s veľa hodnotami (typicky `date`). My ho máme len na 4 hodnoty.

---

## `split_data` (riadky 53–58)

```python
train, test = train_test_split(df, test_size=0.2, random_state=42)
X_train, y_train = train.drop(columns="co"), train["co"]
```

- **Poradie podľa zadania:** najprv rozdelenie riadkov na train a test, potom každá časť na vstupy X a výstup y, potom normalizácia.
- **80/20:** zvyčajný pomer, train 5 837 a test 1 460 hodín. Cvičenie 2, slajd 8 uvádza delenie train/val/test, napr. 8:1:1. Zadanie 2 však píše, že validačnú množinu netreba. Neurónová sieť si ju odreže z train (15 %), viac v `07_neural_network.md`.
- **`random_state=42`:** pri každom spustení rovnaké rozdelenie, takže všetky skripty majú tie isté train a test hodiny.
- **Bez `stratify`:** stratifikácia je pre triedy pri klasifikácii, tu je výstup spojitý.
- **Slabé miesto (je v docs 1.5):** dáta sú časový rad a náhodné delenie dá susedné hodiny do train aj test. Susedné hodiny sú si podobné, takže výsledky na teste sú o niečo lepšie, než keby model predpovedal úplne nové obdobie. Zadanie časové delenie nechce.

---

## `scale` (riadky 61–64)

```python
scaler = StandardScaler().fit(X_train)
return scaler.transform(X_train), scaler.transform(X_test)
```

- **Čo robí:** z každého stĺpca odčíta priemer a vydelí smerodajnou odchýlkou, teda z = (x − μ) / σ. Po škálovaní má každý stĺpec na train priemer 0 a odchýlku 1 (overuje `__main__`, riadky 140–141).
- **Prečo `fit` len na train:** μ a σ sa počítajú len z trénovacích dát a na test sa použijú tie isté. Keby sa počítali aj z testu, test by ovplyvnil trénovanie (data leakage). Rovnako to bolo v zadaní 1. Na slajdoch to výslovne napísané nie je, je to bežné pravidlo.

**Príklad (vymyslené dáta):**
```python
train = pd.DataFrame({"sensor_co": [800, 1000, 1200, 1400], "hour": [0, 6, 12, 18]})
test = pd.DataFrame({"sensor_co": [900, 2000], "hour": [3, 23]})
scaler = StandardScaler().fit(train)
scaler.transform(train); scaler.transform(test)
```
```
mu: [1100. 9.]  sigma: [223.6 6.7]
train po škálovaní: -1.34 -0.45 0.45 1.34   (priemer 0, odchýlka 1)
test 900, 2000:     -0.89  4.02             (test nemá priemer 0, a to je správne)
```

- **Cvičenie 2, slajdy 6 a 7:**
  - slajd 6: príklad, kde mestská populácia (stovky miliónov) prebije percentá internetu. U nás by senzory okolo 1 000 prebili stĺpce s hodnotami 0 a 1.
  - slajd 7: normalizácia (min-max) a štandardizácia (z-score), škálovanie „pre modely využívajúce gradientný zostup aj založené na vzdialenostiach“. To sú sieť, SVR, K-means a PCA.
- **Pozor, slajd 7 je v jednej veci zavádzajúci.** Píše, že štandardizácia „mení rozsah aj distribúciu“, a obrázok ukazuje, ako zo zošikmených dát vznikne zvon. Z-score je však lineárny posun a natiahnutie, tvar rozdelenia sa nemení. Overené: šikmosť pred aj po z-score je 1,848.
- **Prečo štandardizácia (z-score) a nie min-max:**
  - PCA na cvičení 6 (slajd 5) začína krokom „štandardizácia dát“.
  - Pri extrémnej hodnote min-max viac stlačí bežné hodnoty (príklad nižšie).
  - Slajd 7 odporúča z-score pre premenné „s Gaussovým rozdelením (povedzme)“. Naše senzory sú zošikmené, takže je to pravidlo od oka. Min-max by fungoval tiež, len horšie znáša extrémy.
```
hodnoty 800, 1000, 1200, 1400, 5000
min-max: 0.00 0.05 0.10 0.14 1.00     ← bežné hodnoty natlačené do 0 až 0,14
z-score: -0.69 -0.56 -0.43 -0.31 1.98
```
- **Prečo sa výstup `co` neškáluje:** chce to zadanie a RMSE tak vychádza priamo v mg/m³. Slajd 7 má k tomu bod „Diskusia: vstupné a výstupné veličiny“.
- **Strom a les** škálovanie nepotrebujú (porovnávajú s prahom). Cvičenie 7, slajd 2 to hovorí tiež: „nemusíme ani normalizovať“. Dostávajú však rovnaké dáta, aby bolo porovnanie férové. Malý strom na obrázok sa trénuje na neškálovaných dátach, aby boli prahy v pôvodných jednotkách.

---

## `explore_data` (riadky 67–130)

Funkcia nič nemení, len vypisuje a kreslí. Podľa jej výstupu som nastavil čistenie. Je to základná kontrola dát zo slajdu 9 cvičenia 2 (EDA: „začiatok práce s datasetom“). **Bonusová EDA je iný súbor,** `eda.py` (`05_eda.md`). Táto funkcia je „dôkazový materiál“ k sekcii 1 dokumentácie:

- tvar, `info()`, `describe()`,
- duplikáty (150 rovnakých riadkov),
- kontrola, že `month` a `weekday` sedia s `date` (0 nezhôd) a crosstab mesiac × obdobie,
- min a max každého merania a podrobnosti o teplote nad 40 °C,
- graf `outliers_sorted.png`: 200 najväčších hodnôt `co` a teploty zoradených podľa veľkosti, aby bol vidieť prípadný skok. Rovnaká metóda ako v zadaní 1,
- hranica IQR pre `co` (len výpis, nič sa nemaže),
- tabuľka chýbajúcich hodnôt a koľko riadkov nemá merania, `co` alebo oboje,
- počet riadkov po čistení a percento pôvodných dát.

---

## `add_title` (riadky 18–23)

Pomocná funkcia na grafy: tučný nadpis, pod ním podnadpis a `tight_layout` s miestom navrchu. Používajú ju všetky skripty, aby grafy vyzerali rovnako.

---

## Otázky a odpovede

**Prečo ste zmazali horúce hodiny, keď sú možno reálne?** Popis stĺpca dáva pri teplote pevný rozsah −5 až 40 °C, pri senzoroch len približný. Ide o 0,6 % dát a v dokumentácii je napísané aj to, že môže ísť o reálne horúčavy.

**Prečo ste nemazali outliery v `co`?** Je to cieľ a vysoké hodnoty sú reálne smogové hodiny. IQR by zmazalo práve 215 hodín, ktoré má model vedieť predpovedať.

**Prečo nedopĺňate chýbajúce `co` priemerom?** Model by sa učil aj testoval na vymyslených hodnotách.

**Prečo nie one-hot pre hodinu?** Pridalo by 24 stĺpcov a strom si hodinu rozdelí prahom sám. Nevýhoda (23 a 0 sú ďaleko) je spomenutá v dokumentácii.

**Čo je data leakage a kde ste si na to dali pozor?** Keď informácia z testovacích dát ovplyvní trénovanie. Preto sa scaler (a neskôr PCA, korelácie, les aj K-means) učí len na train.

**Nie je `sensor_co` podvod? Predpovedáte CO z CO.** Nie je.
- `sensor_co` je odozva lacného chemického senzora, bez jednotky (popis stĺpcov v PDF).
- `co` je meranie referenčného analyzátora v mg/m³.
- Pri predpovedi lacný senzor máš, analyzátor nie. Model kalibruje lacný senzor.
- Korelácia je 0,88, nie 1.

**Prečo ste nedali namiesto NaN nulu alebo priemer?** Nula je pri senzore nemožná hodnota. Cieľ sa nedopĺňa a senzory chýbajú všetky naraz (slajd 4, tabuľka v `handle_missing`).

**Prečo nie `drop_first=True` pri one-hot?** Ten rieši dokonalú kolinearitu pri lineárnej regresii bez regularizácie. Strom, SVR a sieť to netrápi a so 4 stĺpcami sa výsledok ľahšie číta.

**Nie je `month` vlastne label encoding s falošným poradím?** Mesiac poradie má (je to čas), problém je len prechod 12 → 1. Strom delí prahom a v dokumentácii je to spomenuté.

**Cvičenie hovorí 8:1:1, kde máte validačnú množinu?** Zadanie 2 ju výslovne nechce. Sieť ju má kvôli EarlyStopping.

**Spraví štandardizácia z dát normálne rozdelenie?** Nie. Je to lineárna transformácia, tvar rozdelenia ostane rovnaký (šikmosť 1,848 pred aj po). Obrázok na slajde 7 je v tomto zavádzajúci.

**Zmazali ste 23 % dát, nevadí to?** 2 001 zmazaných riadkov nemalo cieľ alebo žiadne meranie a 150 boli duplikáty. Nebolo sa z nich čo naučiť. Ostalo 7 297 hodín na 14 vstupov.

**Bude model fungovať v inom meste alebo roku?** Nemusí. Dáta sú reprezentatívne len pre toto meranie a obdobie 2004/2005 (slajd 3, „reprezentatívne problému“).
