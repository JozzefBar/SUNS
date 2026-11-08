# Obhajoba: ťahák

Odpovede „na obhajobu“ z vysvetľovania zadania 2, zoradené podľa kapitol dokumentácie. Pri každej téme je uvedené, k čomu patrí, čo povedať (citát) a čísla, ktoré treba vedieť.

---

## Metriky

### Prečo R² a nie konfúzna matica

**K čomu:** zadanie 2 je regresia (predpovedá sa číslo), zadanie 1 bola klasifikácia.

- Výstup je spojité číslo, takže presne trafiť hodnotu sa takmer nikdy nepodarí. Počítať „správne odpovede“ preto nemá zmysel.
- Namiesto toho meriame, o koľko sa model mýli (MSE, RMSE), a ako si stojí oproti modelu, ktorý vždy tipne priemer (R²).
- Konfúznu maticu nahrádzajú grafy reziduálov.
- R² sa píše ako desatinné číslo, nie v %, a môže byť záporné. Vtedy je model horší než tipovanie priemeru.

### MSE a RMSE

**K čomu:** tabuľky výsledkov v častiach 2 a 4.

- RMSE = √MSE. Nesú tú istú informáciu a poradie modelov vyjde pri oboch rovnaké.
- MSE je v (mg/m³)². RMSE je v mg/m³, rovnako ako CO, a hovorí, o koľko sa model zvyčajne pomýli.
- Chyby sa umocňujú, aby sa kladné a záporné navzájom nevyrušili a aby sa veľké chyby trestali viac.
- MSE modely minimalizujú pri trénovaní (`nn.MSELoss`, strom pri delení).
- R² = 1 − MSE modelu / MSE modelu, ktorý tipuje priemer.

**Čísla:** SVR na teste má MSE 0,091 a RMSE 0,302. R² = 1 − 0,091 / 2,08 = 0,956.

---

## 2 Modely

### Prečo SVR, keď zadanie hovorí SVM

- SVR je SVM pre regresiu, SVC je jeho variant pre klasifikáciu. Cvičenie 7, slajd 24: SVM „vie riešiť aj regresné problémy“.
- Okrem `kernel`, `C` a `gamma` má SVR navyše pásmo `epsilon`.

### Obr. 2: malý strom

**K čomu:** zadanie chce jeden strom zobraziť a pri veľkom strome dovoľuje natrénovať menší.

- Kreslí ho funkcia `plot_small_tree` v `task2.py` pomocou `plot_tree` zo sklearn.
- **Nie je to najlepší strom.** Najlepší strom má 225 listov a hĺbku 12. Tento je samostatný strom s hĺbkou 3, len na ukážku (R² na teste 0,856 oproti 0,908).
- Je natrénovaný na neškálovaných dátach, aby boli prahy v jednotkách senzora. Škálovanie nemení poradie hodnôt, takže delenia vyjdú rovnaké.
- Ako čítať box:
  - otázka hore, pri True sa ide doľava,
  - `samples` je počet trénovacích hodín v boxe,
  - `value` je priemerné CO, v liste je to predpoveď.
- Všetkých 7 delení používa `sensor_nmhc`.

### min_samples_leaf (vybraný strom)

**K čomu:** tab. 3, vybraný strom má `min_samples_leaf = 20`.

> „Každý list musí mať aspoň 20 hodín, takže predpoveď je priemer aspoň 20 hodín a jedna zvláštna hodina ju nepokazí. Je to lepšie než `max_depth`, lebo strom ide hlboko tam, kde je veľa dát, a zastaví sa tam, kde ich je málo.“

**Príklad:** 19 hodín má CO 2,0 a jedna zvláštna hodina 8,0. Ak dostane zvláštna hodina vlastný list, predpoveď v ňom je 8,0. Ak musí byť v liste s ostatnými, predpoveď je (19 × 2,0 + 8,0) / 20 = 2,3.

**Čísla (R² na teste):** strom bez obmedzenia 0,861 (na train 1,000), najlepšia hĺbka 8 dala 0,900, `min_samples_leaf = 20` dalo 0,908.

### Hyperparametre stromu a lesa

| parameter | čo robí | výsledok (R² na teste) |
|---|---|---|
| `max_depth` | koľko otázok môže strom položiť za sebou | 3: 0,856; 8: 0,900; 15: 0,864 (na train 0,998) |
| `min_samples_leaf` | najmenší počet hodín v liste | 20: 0,908, vybraný strom |
| `min_impurity_decrease` | otázku pridá, len ak zníži chybu aspoň o túto hodnotu | 0,001: 0,901 |
| `ccp_alpha` | oreže hotový strom, väčšia hodnota = viac strihania | 0,001: 52 listov, 0,901; 0,01: 10 listov, 0,865 |
| `n_estimators` (les) | počet stromov | 50, 100 aj 300: 0,935 |
| `max_features` (les) | z koľkých náhodných stĺpcov strom vyberá pri každej otázke | sqrt (3 stĺpce): 0,939, vybraný les; 0,5: 0,936 |
| `criterion` (les) | podľa akej chyby strom vyberá otázku | absolute_error: 0,932 a 4× pomalšie |

### Pretrénovanie lesa

**K čomu:** tab. 4 a obr. 6. Les má veľký rozdiel medzi train a testom.

> „Les je pretrénovaný, ale na teste je lepší ako strom. Obmedzenie hĺbky alebo listu zmenšilo rozdiel, no test sa zhoršil, tak som ho nechal bez obmedzenia.“

- Pozor, strom **nevyšiel lepšie**. Má len menší rozdiel medzi train a testom.
- Pri lese je veľký rozdiel normálny. Stromy rastú do konca a každú trénovaciu hodinu videlo asi 63 % stromov. Tie ju predpovedia skoro presne, preto vyzerá chyba na train taká malá.

**Čísla:**
- strom: RMSE 0,386 na train, 0,436 na teste (R² 0,908),
- les: RMSE 0,142 na train, 0,356 na teste (R² 0,939),
- les s `min_samples_leaf = 5`: RMSE na teste 0,374 (R² 0,933),
- les s `max_depth = 10`: RMSE na teste 0,377 (R² 0,932).

### Hyperparametre SVR

**K čomu:** tab. 5. Predstava: SVR je cesta cez body. Bod na ceste je v poriadku, bod mimo cesty dostane pokutu.

> „SVR preloží dátami krivku s pásmom širokým `epsilon`, v ktorom sa chyby nepočítajú. `C` určuje, ako prísne sa trestajú chyby mimo pásma, a `gamma`, ako veľmi sa krivka môže kriviť. Veľké `C` alebo veľká `gamma` vedú k pretrénovaniu. Najlepšie vyšlo RBF s `C = 100`.“

| parameter | čo to je na ceste | výsledok (R² na teste) |
|---|---|---|
| `epsilon` | šírka cesty, chyby do 0,1 mg/m³ sa odpúšťajú | 0,1 (predvolené); 0,3: 0,949 |
| `C` | výška pokuty | 0,1: 0,906; 1: 0,942; 10: 0,953; **100: 0,956**; 300: 0,953 |
| `kernel` | typ cesty | linear: 0,905; rbf: 0,942 (pri C = 1) |
| `gamma` | ako ostro môže cesta zatáčať, predvolene 1/14 | 0,01: 0,934; 0,5: 0,994 na train, 0,938 na teste |
| `degree`, `coef0` | len pri jadre poly | stupeň 2: 0,615; s `coef0 = 1`: 0,932; stupeň 3: 0,944 |

- Poly so stupňom 2 bez `coef0` vidí len druhé mocniny: (−2)² = (+2)². Nerozlíši teda hodinu 2 nad priemerom od hodiny 2 pod priemerom.

### Ťahák: čo robí model zložitejším

| model | zložitejší, hrozí pretrénovanie | jednoduchší |
|---|---|---|
| strom | väčšie `max_depth` | väčšie `min_samples_leaf`, `min_impurity_decrease`, `ccp_alpha` |
| les | menej obmedzené stromy | `min_samples_leaf`, `max_depth` |
| SVR | väčšie `C`, väčšia `gamma`, užšie `epsilon` | menšie `C`, menšia `gamma`, širšie `epsilon` |

- `n_estimators` pretrénovanie nespôsobuje, viac stromov len ustáli priemer.
- Pre-pruning (`max_depth`, `min_samples_leaf`, `min_impurity_decrease`) zastaví rast vopred. Post-pruning (`ccp_alpha`) oreže hotový strom.
- `random_state=0` nie je hyperparameter kvality. Zaručí len, že pri každom spustení vyjde to isté.

### Grafy reziduálov (obr. 5 až 7, 12, 16)

**K čomu:** zadanie chce vidieť reziduály, nie skutočnú hodnotu oproti predpovedanej.

- Reziduál = skutočná − predpovedaná hodnota.
- Vľavo je reziduál podľa predpovede, vpravo histogram. Hore je trénovacia množina, dole testovacia.

**Otázky a odpovede:**
- **Čo znamená kladný reziduál?** Model predpovedal menej, než bolo.
- **Prečo má strom zvislé pásy?** Všetky hodiny v jednom liste majú rovnakú predpoveď.
- **Kde vidno pretrénovanie?** Pri lese: na train je oblak úzky, na teste široký.
- **Prečo má SVR dva stĺpce pri nule?** Pásmo `epsilon` = 0,1. 65 % trénovacích reziduálov je do 0,1 a asi štvrtina leží presne na okraji pásma.
- **Prečo tvar lievika?** Vysokých hodnôt je v dátach málo a modely ich podhodnocujú.

**Čísla:**
- priemer reziduálov na teste je −0,02 až 0,00,
- SVR má RMSE 0,221 pri predpovediach pod 2 mg/m³ a 0,509 nad 4 mg/m³,
- pri skutočnom CO nad 5 je priemerný reziduál +0,40 pri strome, +0,34 pri lese a +0,21 pri SVR,
- SVR dalo pri dvoch testovacích hodinách zápornú predpoveď (najmenej −0,19).

---

## 3 Redukcia dimenzie

### Čo je dimenzia a redukcia

- Dimenzia je počet čísel, ktorými popíšeš jednu vec. Hodina má 14 čísel, teda 14 dimenzií.
- Redukcia dimenzie znamená popísať hodinu menej číslami a stratiť pritom čo najmenej informácie.
- Dá sa to preto, že niektoré stĺpce hovoria skoro to isté (výška a hmotnosť, naše senzory).

### Výber troch príznakov (3.1, obr. 8)

**K čomu:** zadanie hovorí: „Vyberte si 3 príznaky…, pri ktorých budete vedieť graf analyzovať.“ Pevné pravidlo pre výber nie je.

> „Zadanie výber nechávalo na mne, mal to byť graf, z ktorého sa dá vyčítať závislosť. Na prvú os som dal `sensor_nmhc`, lebo s CO súvisí najviac. Senzory spolu všetky silno korelujú, tak som z nich pridal už len `sensor_nox`, ktorý ide proti CO. Tretia je hodina, najsilnejší nesenzorový stĺpec, na ktorom sú vidieť dopravné špičky.“

- Pravidlá výberu:
  - os musí súvisieť s CO,
  - osi sa nemajú opakovať,
  - os sa má dať vysvetliť.
- Hodina má koreláciu len 0,36, lebo závislosť má dva vrcholy (9:00 a 19:00), nie tvar priamky.
- Slabé miesto: `sensor_nox` je so `sensor_nmhc` tiež silno spätý (−0,79). Vybral som ho pre opačný smer, nie pre nezávislosť.

**Čísla (všetky hodiny):**
- korelácia s co: `sensor_nmhc` 0,92, `sensor_co` 0,88, `sensor_o3` 0,85, `sensor_nox` −0,70, `sensor_no2` 0,63, `hour` 0,36, ostatné stĺpce najviac 0,16,
- korelácia so `sensor_nmhc`: `sensor_co` 0,89, `sensor_o3` 0,88, `sensor_nox` −0,79, `sensor_no2` 0,77,
- priemerné CO podľa hodiny: 5:00 0,70, 9:00 2,95, 19:00 3,71.

### PCA: čo to je (3.2, obr. 9)

> „PCA zlúči stĺpce, ktoré hovoria to isté, do menšieho počtu nových stĺpcov. Nechá tie, v ktorých sa dáta najviac líšia.“

> „Pri pôvodných príznakoch som 3 stĺpce vybral. PCA zmiešala všetkých 14 do 3 nových, každý je vážený súčet pôvodných stĺpcov s váhami z tab. 7.“

- Každá hodina dostane 3 nové čísla: PC1, PC2 a PC3. Tab. 7 nie sú dáta, je to recept, ako ich vyrátať.
- PC1 je hlavne priemer senzorov, PC2 počasie a PC3 jar oproti jeseni.
- Príklad: hodina október 19:00 (CO 4,7) má PC1 3,68. Hodina júl 4:00 (CO 0,5) má PC1 −0,73.

**Čísla:** 30,9 % + 18,9 % + 14,2 % = 64,0 % variancie.

### Ako sa určili váhy (tab. 7)

> „PCA hľadá také váhy, pri ktorých sa nové číslo medzi hodinami najviac líši, pričom súčet štvorcov váh je 1. Senzory sa hýbu spolu, preto majú v PC1 veľké váhy. PC2 a PC3 hľadajú to isté, ale nesmú opakovať predchádzajúce komponenty. Počítač to vyráta cez vlastné vektory kovariančnej matice.“

- `sensor_nox` má zápornú váhu, lebo sa hýbe opačne. Vlhkosť a deň v týždni majú váhu skoro 0.
- Percento pri komponente = jej rozptyl / súčet rozptylov všetkých 14 stĺpcov (spolu 14).

**Čísla (rozptyl nového čísla pri rôznych váhach):**
- len `sensor_nmhc`: 1,00,
- všetkých 14 stĺpcov s rovnakou váhou: 1,30,
- najlepší z 1 000 náhodných pokusov: 2,86,
- 5 senzorov s rovnakou váhou: 4,02,
- **váhy PC1: 4,32**, čo je 4,32 / 14 = 30,9 %,
- PC2 má rozptyl 2,65 a PC3 1,98.

### Pasce pri PCA

- **Prečo najprv štandardizácia?** Senzory majú hodnoty okolo 1 000, hodina 0 až 23. Bez štandardizácie by PCA vždy „vybrala“ senzory len kvôli veľkým číslam.
- PCA sa učí (`fit`) len na trénovacích dátach, testovacie sa iba transformujú (`transform`).
- `co` do PCA nevstupuje, v grafe je len ako farba.
- Najväčšia variancia neznamená najväčší vzťah k CO. PC2 a PC3 korelujú s co len −0,25 a −0,01.
- Znamienko komponentu je ľubovoľné, os môže smerovať na ktorúkoľvek stranu.
- **Prečo nie t-SNE?** Podľa cvičenia 6, slajdu 12 sa nedá použiť na nevidené dáta a je nedeterministické. UMAP nie je nainštalovaný.

### Porovnanie grafov (3.3)

> „V oboch grafoch CO rastie so senzormi: v prvom pozdĺž `sensor_nmhc`, v druhom pozdĺž PC1, ktorá je zložená z tých istých senzorov. Prvý graf má zrozumiteľné osi a ukazuje dopravné špičky, no len 3 stĺpce. Graf PCA zhŕňa všetkých 14 stĺpcov, ale PC2 a PC3 ukazujú počasie a ročné obdobie, ktoré s CO skoro nesúvisia.“

- PCA nevie nič o CO. Preto aj PC1 súvisí s CO menej (0,86) než samotný `sensor_nmhc` (0,91).

**Čísla (train):** PC1 koreluje so `sensor_nmhc` 0,96 a so `sensor_nox` −0,83.

---

## 4 Výber príznakov

### 4.3 PCA podľa variancie (obr. 11)

> „PCA zo 14 stĺpcov vyrobila nové čísla. Nechal som ich toľko, aby zachovali 95 % variancie, a to je 8. SVR som natrénoval na týchto 8 číslach.“

**Otázky a odpovede:**
- **Prečo 95 %?** Stratí sa len 5 % rozdielov a vstupov ubudne skoro polovica (zo 14 na 8).
- **Prečo nie 3 ako v časti 3?** Tri boli kvôli kresleniu a zachovajú len 64 %. Zadanie navyše chce zvoliť hodnotu variancie, nie počet.
- **Prečo dopadla PCA najlepšie zo zmenšených množín?** Nevyhadzuje celé stĺpce, len ich mieša.
- **Prečo neprekonala všetkých 14 stĺpcov?** PCA nevie nič o CO a časť z vyhodených 4,7 % modelu predsa pomáhala.

- V kóde je to `PCA(n_components=0.95)`. Desatinné číslo znamená podiel variancie, ktorý sa má zachovať.

**Čísla:**
- 7 komponentov zachová 92,5 %, 8 komponentov 95,3 %,
- výsledky SVR na teste:

| množina | počet vstupov | R² | RMSE |
|---|---|---|---|
| všetky stĺpce | 14 | 0,956 | 0,302 |
| PCA | 8 | 0,943 | 0,345 |
| dôležitosť z lesa | 8 | 0,937 | 0,362 |
| korelácia s co | 6 | 0,928 | 0,388 |
| korelácia bez silno korelovaných dvojíc | 4 | 0,908 | 0,437 |
