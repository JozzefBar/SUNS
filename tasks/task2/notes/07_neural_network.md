# neural_network.py: neurónová sieť pre regresiu (bonus 1 b)

**Bod zadania (nepovinný):** natrénovať umelú neurónovú sieť. Zadanie upozorňuje: pozor na zmenu typu problému, nejde o klasifikáciu, treba prispôsobiť sieť aj analýzu výsledkov.

**Dokumentácia:** sekcia 5.3 (tab. 11, obr. 15, 16).
**Grafy:** `nn_history.png`, `residuals_nn.png`.

---

## Prehľad

| Čo | Riadky | Načo |
|---|---|---|
| `EXPERIMENTS`, `PATIENCE` | 14–16 | 4 nastavenia siete, trpezlivosť EarlyStopping |
| `NetworkModel` | 19–27 | obal, aby sa sieť dala vyhodnotiť funkciami zo sklearn časti |
| `build_network` | 30–37 | poskladá vrstvy |
| `train_network` | 40–71 | trénovanie s EarlyStopping |
| `describe` | 74–75 | text nastavenia do tabuľky a grafu |
| `plot_history` | 78–90 | priebeh trénovacej a validačnej chyby |
| `__main__` | 93–118 | rozdelenie, škálovanie, 4 siete, výber najlepšej, grafy |

---

## Čo sa zmenilo oproti zadaniu 1 (klasifikácia → regresia)

| | Zadanie 1 | Zadanie 2 |
|---|---|---|
| výstupná vrstva | 1 neurón, sigmoid (je súčasťou `BCEWithLogitsLoss`) | 1 neurón **bez aktivácie** (lineárny), predpovedá priamo mg/m³ |
| chybová funkcia | `BCEWithLogitsLoss` (binárna cross-entropy) | **`MSELoss`** (stredná kvadratická chyba) |
| vyhodnotenie | úspešnosť, konfúzna matica | **MSE, RMSE, R², reziduály** |

**Prečo lineárny výstup:** sigmoid by stlačil výstup do 0 až 1, ale CO je od 0,1 do 11,9. Cvičenie 3: pri regresii má výstupná vrstva lineárnu aktiváciu.
**Prečo MSE:** cvičenie 4: „MSE pre regresiu, cross-entropy pre klasifikáciu“. Je to tá istá metrika, ktorou model vyhodnocujeme.

---

## Rozdelenie dát (`__main__`, riadky 94–99)

```python
X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(X_train_raw, y_train, test_size=0.15, random_state=42)
scaler = StandardScaler().fit(X_fit_raw)
```

- **Testovacia množina je rovnaká** ako pri ostatných modeloch (1 460 hodín), takže výsledky sa dajú porovnať.
- **Validačná množina** (15 % z trénovacej, 876 hodín) je potrebná pre EarlyStopping. Odreže sa **z trénovacej**, test sa nedotkne.
- Sieť sa učí na zvyšných **4 961** hodinách.
- **Scaler sa učí len na tých 4 961 hodinách.** Validačná množina musí byť pre sieť „nevidená“ rovnako ako test.
- Dôsledok: trénovacie čísla siete v tab. 11 sú z 4 961 hodín, pri SVR zo všetkých 5 837. V dokumentácii je to napísané.

---

## `build_network` (30–37)

```python
for neurons in hidden_layers:
    layers += [nn.Linear(size, neurons), nn.ReLU()]
layers.append(nn.Linear(size, 1))
```

- `hidden_layers` je n-tica počtov neurónov, napr. `(64, 32)` = 2 skryté vrstvy.
- Každá skrytá vrstva je `Linear` (váhy a bias) + `ReLU` (max(0, x)), ktorá dáva sieti nelinearitu.
- Posledná vrstva je `Linear(…, 1)` **bez aktivácie**, teda jedno číslo, predpoveď CO.
- Pre `(64, 32)`: 14 → 64 → 32 → 1.

---

## `train_network` (40–71), krok po kroku

1. `torch.manual_seed(0)`: rovnaké počiatočné váhy a poradie dávok pri každom spustení.
2. Dáta na tenzory `float32`.
3. `Adam(lr=…)`: optimalizátor, ktorý si pre každú váhu prispôsobuje krok. Rovnaký ako v zadaní 1.
4. `DataLoader(batch_size=64, shuffle=True)`: v každej epoche iné náhodné poradie dávok po 64 hodinách.
5. **Jedna epocha** (riadky 53–58), pre každú dávku:
   - `zero_grad`: vynulovať gradienty z minulej dávky,
   - výpočet predikcie a `MSELoss`,
   - `backward`: spätné šírenie chyby, gradienty,
   - `step`: posun váh.
   - `squeeze(1)` zmení výstup z tvaru (64, 1) na (64), aby sa správne odčítal od `y`.
6. **Po epoche** (60–64): `network.eval()` a `torch.no_grad()`. Spočíta sa MSE na celej trénovacej aj validačnej množine a uloží do `history`.
7. **EarlyStopping** (65–68):
   - ak je validačná chyba najnižšia doteraz, uloží sa kópia váh (`copy.deepcopy(state_dict())`) a číslo epochy,
   - ak sa 20 epoch (`PATIENCE`) nezlepšila, trénovanie sa zastaví.
8. `load_state_dict(best_weights)` (70): **návrat k váham z najlepšej epochy**, nie z poslednej.
9. Vráti `NetworkModel` (obal), históriu ako DataFrame a najlepšiu epochu.

**Prečo `deepcopy`:** `state_dict()` vracia odkazy na živé váhy. Bez kópie by sa „najlepšie“ váhy ďalším trénovaním prepísali.

**`NetworkModel` (19–27):** má metódu `predict(X)` ako sklearn modely. Vďaka tomu sa dá sieť vyhodnotiť tými istými funkciami `evaluate` a `plot_residuals` z `models.py`.

---

## Experimenty (`EXPERIMENTS`, riadok 15) a prečo

Základ je **(64, 32), rýchlosť učenia 0,001**. Ďalšie pokusy menia vždy **jednu** vec, aby bolo jasné, čo spôsobilo rozdiel.

| Skryté vrstvy | Rýchlosť učenia | Prečo | Epoch (najlepšia) | MSE val | R² train | R² test |
|---|---|---|---|---|---|---|
| **64, 32** | 0,001 | základ, podobný ako v zadaní 1 | 127 (107) | **0,135** | 0,961 | 0,945 |
| 32 | 0,001 | menšia sieť, 1 vrstva | 188 (168) | 0,157 | 0,943 | 0,941 |
| 128, 64 | 0,001 | väčšia sieť | 90 (70) | 0,136 | 0,964 | 0,946 |
| 64, 32 | 0,01 | 10× väčší krok učenia | 69 (49) | 0,148 | 0,950 | 0,940 |

Ostatné nastavenia sú spoločné:
- **Adam** je rozumná predvolená voľba a `lr = 0,001` je jeho predvolená hodnota.
- **Dávka 64** je kompromis medzi rýchlosťou a šumom.
- **Max. 500 epoch** je len strop, EarlyStopping skončí skôr.
- **Patience 20:** validačná chyba skáče a s menšou trpezlivosťou by sa trénovanie mohlo zastaviť na náhodnom výkyve.

**Výber najlepšej siete** (riadok 112): podľa **najnižšej validačnej chyby** (`MSE val`), **nie** podľa testu. Validačnú množinu tu máme, takže test zostane len na vyhodnotenie. Pri sklearn modeloch validačná množina nie je (zadanie ju nechce), tie sa vyberajú podľa testu.

**Čo si z toho zapamätať:**
- Siete vyšli veľmi podobne, test 0,940 až 0,946.
- Najnižšiu validačnú chybu má základ (0,135). (128, 64) je takmer rovnaká (0,136) a na teste o 0,001 lepšia, to je v rámci náhody.
- Jedna vrstva s 32 neurónmi sa učila najdlhšie a má najvyššiu validačnú chybu.
- Pri `lr = 0,01` bola najlepšia epocha už 49, ale výsledok bol horší. Väčší krok rýchlejšie zíde dole, no menej presne trafí minimum.

---

## Priebeh trénovania (obr. 15)

- Validačná chyba rýchlo klesá asi prvých 10 epoch, potom pomaly.
- Približne od 85. epochy sa drží okolo 0,14. Najnižšia je v epoche 107.
- Ďalších 20 epoch bez zlepšenia, takže stop po epoche 127 a návrat k váham z epochy 107.
- Trénovacia chyba ďalej klesá, validačná nie. Pokračovanie by viedlo k pretrénovaniu, presne preto je tam EarlyStopping.

## Výsledok a reziduály (obr. 16)

- Najlepšia sieť: R² test **0,945**, RMSE 0,338 mg/m³.
- Je lepšia než strom (0,908) a les (0,939), horšia než SVR (0,956).
- Reziduály majú rovnaký lievik ako ostatné modely. Takmer 90 % testovacích reziduálov je medzi −0,5 a 0,5 mg/m³ (riadky 114–115).

---

## Otázky a odpovede

**Čo ste museli zmeniť pre regresiu?** Výstup bez aktivácie, `MSELoss` namiesto cross-entropy, vyhodnotenie cez MSE/RMSE/R² a reziduály namiesto úspešnosti a konfúznej matice.

**Prečo má sieť validačnú množinu, keď ostatné modely nie?** EarlyStopping potrebuje dáta, na ktorých sleduje chybu počas trénovania. Testovaciu na to použiť nemôžem, tá je na konečné vyhodnotenie.

**Ako funguje EarlyStopping?** Po každej epoche sa pozriem na validačnú chybu a pamätám si váhy z najlepšej epochy. Keď sa 20 epoch nezlepší, skončím a vrátim sa k tým najlepším váham.

**Prečo sieť neprekonala SVR?** Dát je málo (približne 5 000 hodín, 14 vstupov) a SVR s RBF jadrom je na takéto tabuľkové dáta veľmi vhodné. Sieť som skúšal len v 4 nastaveniach a učí sa na o 15 % menej hodinách.

**Prečo `torch.manual_seed(0)`?** Aby každé spustenie dalo rovnaké výsledky. Inak by sa náhodné počiatočné váhy a poradie dávok líšili.
