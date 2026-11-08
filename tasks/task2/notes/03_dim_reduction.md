# dim_reduction.py: 3D grafy a PCA

**Body zadania:**
- 3 pôvodné príznaky pred normalizáciou v 3D grafe, farba podľa výstupu, vyčítať závislosť (1 b),
- dáta po normalizácii bez výstupu zmenšené na 3 dimenzie (PCA), 3D graf, farba podľa výstupu (1 b),
- porovnať oba grafy.

V PDF sa pri farbení píše „count“. Je to zvyšok zo staršieho zadania a myslí sa tým náš výstup `co`.

**Dokumentácia:** sekcia 3 (obr. 8, 9, tab. 7).
**Grafy:** `scatter3d_raw.png`, `scatter3d_pca.png`.

---

## Prehľad

| Čo | Riadky | Načo |
|---|---|---|
| `RAW_FEATURES` | 8–9 | 3 pôvodné príznaky na osi |
| `plot_3d` | 12–26 | 3D bodový graf s farbou podľa CO, spoločný pre oba grafy |
| `run_pca` | 29–37 | PCA na 3 komponenty, vypíše varianciu a loadingy |
| `__main__`, časť 1 | 40–50 | graf pôvodných príznakov a čísla k jeho rozboru |
| `__main__`, časť 2 | 52–67 | PCA, čísla k rozboru a graf komponentov |

---

## Časť 1: tri pôvodné príznaky (`RAW_FEATURES`, riadky 8–9 a 40–50)

**Prečo `sensor_nmhc`, `sensor_nox` a `hour`:**
- `sensor_nmhc` má s `co` najvyššiu kladnú koreláciu (0,92).
- `sensor_nox` má najvyššiu zápornú (−0,70). Keď rastie, CO klesá.
- `hour` (0,36) dáva časový pohľad (dopravné špičky) a dá sa dobre vysvetliť.
- Prečo nie ďalší senzor: `sensor_co`, `sensor_o3` a `sensor_no2` korelujú so `sensor_nmhc` 0,77 až 0,89. Body by ležali skoro na jednej priamke a graf by nepovedal nič nové.
- Korelácie sú tu z celých vyčistených dát (7 297 hodín), lebo v grafe sú všetky hodiny. V časti 4 sa počítajú len z trénovacej množiny, preto tam vychádza 0,91 a 0,35.

**„Pred normalizáciou“:** do grafu idú pôvodné hodnoty z `prepare_data()` (riadok 40), nie výstup `scale`. Na osiach sú preto skutočné jednotky senzora a hodiny 0–23.

**`plot_3d` (12–26):**
- `np.argsort(co)` zoradí body podľa CO a vysoké CO sa kreslí nakoniec, teda navrch. Inak by ich prekryla masa nízkych hodnôt (riadky 14–15).
- `c=co, cmap="viridis"`: farba podľa CO, tmavofialová je nízke a žltá vysoké. `colorbar` ukazuje stupnicu v mg/m³.
- `view` (riadok 22, `ax.view_init`): uhol pohľadu (výška, otočenie). Pôvodný graf je `(10, -100)`, teda takmer zboku: hodina je zvislo a `sensor_nmhc` vodorovne. V predvolenom uhle sa os hodín nedala prečítať, učiteľ v kontrole na to upozornil.

**Čo z grafu vyčítať (čísla vypisujú riadky 46–50):**
- **Farba sa mení pozdĺž `sensor_nmhc`.** Priemerné CO podľa odozvy senzora:

  | `sensor_nmhc` | priemerné CO (mg/m³) | hodín |
  |---|---|---|
  | do 750 | 0,80 | 1 900 |
  | 1 250 – 1 500 | 4,26 | 803 |
  | nad 1 750 | 8,25 | 28 |

- **`sensor_nox` naopak:** nad 1 500 je priemerné CO 0,63 mg/m³, pod 800 je 3,01 mg/m³. Senzory spolu korelujú −0,79, preto body v rovine týchto dvoch senzorov tvoria zahnutý pás.
- **Hodina:** svetlé body tvoria dva vodorovné pásy, ráno a večer. Nočné hodiny dole sú tmavé a pri nízkom `sensor_nmhc`. Priemerné CO je najnižšie o 5:00 (0,70) a má vrcholy o 9:00 (2,95) a 19:00 (3,71), čo sú dopravné špičky.
- **Záver:** vysoké CO je pri vysokej odozve `sensor_nmhc`, nízkej odozve `sensor_nox` a v čase špičky.

---

## Časť 2: PCA na 3 komponenty (`run_pca` 29–37, `__main__` 52–67)

### Čo je PCA

**Ľudsky:**
- Máme 14 stĺpcov, ktoré sa navzájom prekrývajú (senzory merajú skoro to isté).
- PCA nájde nové osi tak, aby **prvá os zachytila čo najväčší rozptyl dát**, druhá najväčší zo zvyšku a tak ďalej. Osi sú na seba kolmé.
- Keď nechám len prvé 3 osi, mám dáta v 3D s čo najmenšou stratou informácie.

**Technicky:**
- Komponenty sú vlastné vektory kovariančnej matice štandardizovaných dát.
- `explained_variance_ratio_` = podiel celkového rozptylu, ktorý vysvetlí každá komponenta.
- `components_` = **loadingy**: váhy pôvodných stĺpcov v každej komponente. Komponent = vážený súčet pôvodných stĺpcov.
- `transform` premietne body na nové osi.

**Prečo po normalizácii:** PCA hľadá smery najväčšieho rozptylu. Bez škálovania by vyhrali senzory s hodnotami okolo 1 000 len preto, že majú veľké čísla. Zadanie aj cvičenie 6 hovoria najprv štandardizovať.

**Prečo bez výstupu:** PCA má zmenšiť **vstupy**. `co` je to, čo chceme predpovedať, takže v grafe je len ako farba.

**Prečo `fit` len na train (riadok 31):** rovnaké pravidlo ako pri scaleri. Do grafu sa potom transformujú train aj test (riadok 62), takže v grafe je všetkých 7 297 hodín.

**Prečo PCA a nie UMAP alebo t-SNE:** UMAP nie je nainštalovaný. t-SNE sa podľa cvičenia 6 nedá použiť na nové dáta (nemá `transform`). PCA navyše potrebujeme aj v kroku 4.

### Výsledok

- **Vysvetlená variancia:** PC1 30,9 %, PC2 18,9 %, PC3 14,2 %, spolu **64,0 %**. Zvyšných 36 % je v ďalších 11 komponentoch, ktoré v grafe nie sú.
- **Loadingy (tab. 7) a čo znamenajú:**
  - **PC1 = senzory.** `sensor_co` 0,43, `sensor_nmhc` 0,46, `sensor_no2` 0,40, `sensor_o3` 0,42, `sensor_nox` −0,40. PC1 rastie, keď stúpajú odozvy senzorov a klesá `sensor_nox`. S `co` koreluje 0,86 na train.
  - **PC2 = počasie.** Teplota 0,54, leto 0,46, proti nim zima −0,39 a vlhkosť −0,36. Oddeľuje teplé a suché hodiny od studených a vlhkých.
  - **PC3 = jar vs jeseň.** Mesiac 0,55, jeseň 0,56, jar −0,50.
- **Vrstvy v grafe = ročné obdobia** (riadky 56–60 vypisujú priemery komponentov podľa obdobia na train):
  - leto má priemer PC2 2,34, zima −1,84,
  - jeseň má priemer PC3 2,06, jar −1,43.

  Vrstvy vznikli z one-hot stĺpcov `season`, ktoré majú len 0 a 1, takže body z rôznych období sú od seba „odskočené“. Uhol `(20, -60)` som zvolil, aby boli vidieť všetky 4 vrstvy.
- **Farba vo vnútri každej vrstvy** sa mení pozdĺž PC1: záporné PC1 je nízke CO, kladné vysoké. PC2 koreluje s `co` len −0,25 a PC3 −0,01.

---

## Porovnanie grafov (docs 3.3)

| | Pôvodné príznaky | PCA |
|---|---|---|
| Čo je na osiach | konkrétne stĺpce, jednotky senzora a hodiny | kombinácie všetkých 14 stĺpcov, treba ich čítať cez loadingy |
| Koľko informácie | 3 zo 14 vstupov | 64 % rozptylu všetkých vstupov |
| Kde je vidieť CO | pozdĺž `sensor_nmhc` (a proti `sensor_nox`) | pozdĺž PC1, ktorú tvoria tie isté senzory |
| Čo navyše | časový vzor (špičky) | štruktúra podľa obdobia (PC2, PC3), ktorá s CO skoro nesúvisí |

Najväčší rozptyl vo vstupoch nemusí súvisieť s výstupom. PC2 a PC3 sú „veľké“, lebo je v nich počasie a obdobie, ale CO skoro nevysvetľujú.

---

## Otázky a odpovede

**Prečo práve tieto 3 príznaky?** Najsilnejšia kladná a záporná korelácia s CO a hodina, pri ktorej je vidieť dopravné špičky. Ďalšie senzory by ležali na priamke so `sensor_nmhc`.

**Čo sú loadingy?** Váhy pôvodných stĺpcov v komponente. Podľa nich sa dá povedať, čo komponenta „znamená“.

**Prečo sú v PCA grafe vrstvy?** One-hot stĺpce ročného obdobia majú len 0 a 1. Po štandardizácii robia medzi obdobiami skok, takže každé obdobie je vlastná vrstva.

**Koľko informácie stratíte zmenšením na 3 dimenzie?** 36 % rozptylu vstupov (zachované je 64 %).

**Je PC1 to isté ako `sensor_nmhc`?** Nie celkom. Je to vážený súčet všetkých piatich senzorov (a trochu ďalších stĺpcov), preto sa CO pozdĺž nej mení podobne.
