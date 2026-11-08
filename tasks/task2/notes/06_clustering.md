# clustering.py: zhlukovanie a model pre každý zhluk (bonus 2 × 1 b)

**Body zadania (nepovinné):**
- Zhlukovať dáta, aspoň 3 kategórie. Výsledok ukázať v 3D grafe. Pri zhlukovaní použiť viac príznakov než v grafe a nepoužiť výstupný parameter (1 b).
- Najlepší model natrénovať pre jednotlivé zhluky a porovnať s pôvodným výsledkom (1 b).

**Dokumentácia:** sekcia 5.2 (obr. 14, tab. 9 a 10).
**Graf:** `clusters_3d.png`.

---

## Prehľad

| Čo | Riadky | Načo |
|---|---|---|
| `choose_k` | 12–19 | skúsi k = 3 až 6 a vyberie podľa silhouette |
| `plot_clusters` | 22–37 | 3D graf zhlukov v priestore 3 komponentov PCA |
| `scores` | 40–41 | RMSE a R² pre jednu množinu |
| `__main__` | 44–76 | zhlukovanie, profil, model pre každý zhluk, porovnanie |

---

## K-means

**Ľudsky:** zvolím k „stredov“. Každú hodinu priradím k najbližšiemu stredu, potom každý stred posuniem do priemeru svojich hodín a opakujem, kým sa nič nemení. Výsledok: k skupín podobných hodín.

**Technicky (`KMeans`):**
- Minimalizuje súčet štvorcov vzdialeností bodov od stredu ich zhluku (inertia).
- Vzdialenosť je euklidovská, preto **musia byť dáta škálované**. Inak by vzdialenosť určovali len senzory s hodnotami okolo 1 000.
- `n_init=10`: algoritmus sa spustí 10-krát z rôznych náhodných začiatkov a nechá najlepší výsledok. K-means vie skončiť v lokálnom minime.
- `random_state=0`: rovnaký výsledok pri každom spustení.

**Čo ide do zhlukovania:** 14 škálovaných vstupov z trénovacej množiny (`X_train`). **Bez `co`**, ako chce zadanie. Inak by zhluky boli „podľa výsledku“ a model pre zhluky by mal informáciu o výstupe.

---

## Výber k (`choose_k`, 12–19)

**Silhouette skóre:**
- Ľudsky: ako dobre bod sedí vo svojom zhluku oproti najbližšiemu cudziemu.
- Technicky: pre každý bod a = priemerná vzdialenosť k bodom vlastného zhluku, b = priemerná vzdialenosť k bodom najbližšieho iného zhluku, s = (b − a) / max(a, b). Výsledok je priemer cez všetky body.
- Rozsah −1 až 1. Blízko 1 = jasne oddelené zhluky, okolo 0 = zhluky sa prekrývajú.

**Výsledok:** k = 3: 0,207, k = 4: 0,228, **k = 5: 0,257**, k = 6: 0,256. Vybralo sa **k = 5**.

**Poctivo:** 0,26 je nízke skóre, zhluky sa dosť prekrývajú a ostré hranice nemajú. V dokumentácii je to napísané.

---

## 3D graf (`plot_clusters`, 22–37)

- Zhlukuje sa v 14 rozmeroch, no graf má len 3 osi. Body sa preto premietnu na **prvé 3 komponenty PCA** (rovnaké ako v časti 3.2) a farba je číslo zhluku.
- Tým je splnená podmienka zadania: viac príznakov pri zhlukovaní (14) než v grafe (3).
- PCA je tu len na zobrazenie, zhlukovanie ju nepoužíva.

---

## Profil zhlukov (riadky 54–57, tab. 9)

`X_train_raw.assign(co=y_train).groupby(train_clusters).mean()`: priemery **pôvodných** hodnôt v každom zhluku, aby sa dali čítať v jednotkách. `co` je v profile len na porovnanie, do zhlukovania nešlo.

| | Zhluk 0 | Zhluk 1 | Zhluk 2 | Zhluk 3 | Zhluk 4 |
|---|---|---|---|---|---|
| hodín | 1 188 | 1 440 | 927 | 1 108 | 1 174 |
| obdobie | leto | jar | jeseň | zmiešané | zima |
| teplota (°C) | 28,3 | 15,7 | 18,5 | 17,7 | 8,5 |
| `sensor_nmhc` | 918 | 822 | 877 | **1 333** | 815 |
| `sensor_nox` | 855 | 955 | 868 | **552** | 869 |
| `sensor_o3` | 890 | 857 | 934 | **1 632** | 953 |
| `co` (mg/m³) | 1,60 | 1,51 | 1,66 | **4,30** | 1,75 |

- **4 zhluky = ročné obdobia** (100 % hodín jedného obdobia).
- **Zhluk 3 = znečistené hodiny** z jari (39 %), jesene (33 %), zimy (23 %) aj leta. Má vysoké `sensor_nmhc` a `sensor_o3`, nízke `sensor_nox` a priemerné CO 4,30. Priemerná hodina je 14,3, teda častejšie popoludní a večer.

**Prečo zhluky kopírujú obdobia:**
- One-hot stĺpec obdobia má po štandardizácii len 2 hodnoty, napr. pri lete −0,52 a 1,92.
- Dve hodiny z rôznych období sa líšia v **dvoch** takých stĺpcoch o 2,2 až 2,4, čo je v euklidovskej vzdialenosti veľký skok. K-means ich preto oddelí ako prvé.
- Je to rovnaký dôvod ako pri vrstvách v PCA grafe.

---

## Model pre každý zhluk (riadky 59–76, tab. 10)

**Postup:**
1. `global_model = SVR(C=100)` na celom train je pôvodný najlepší model.
2. `test_clusters = kmeans.predict(X_test)` (riadok 51): **testovacie hodiny sa priradia k najbližšiemu stredu** naučenému na train. Zhluky sa neučia znova na teste.
3. Pre každý zhluk: `SVR(C=100)` sa trénuje len na trénovacích hodinách zhluku a predpovedá len jeho testovacie hodiny.
4. **Férové porovnanie:** pôvodný model sa vyhodnotí na tých istých testovacích hodinách zhluku (riadok 70).
5. Riadok „spolu“: predpovede všetkých modelov zhlukov sa spoja a porovnajú s pôvodným modelom na celom teste.

| Zhluk | train / test hodín | pôvodný R² | model zhluku R² |
|---|---|---|---|
| 0 leto | 1 188 / 295 | 0,963 | 0,962 |
| 1 jar | 1 440 / 374 | 0,927 | 0,916 |
| 2 jeseň | 927 / 229 | 0,935 | 0,929 |
| 3 znečistené | 1 108 / 290 | 0,867 | 0,853 |
| 4 zima | 1 174 / 272 | 0,869 | 0,867 |
| **spolu** | 5 837 / 1 460 | **0,956** (RMSE 0,302) | **0,952** (RMSE 0,314) |

**Čo si z toho zapamätať:**
- **Model zhluku bol horší v každom zhluku.** Učí sa len z 927 až 1 440 hodín namiesto 5 837. Vzťah senzorov a CO je v rôznych obdobiach podobný, takže rozdelenie dát pridalo menej, než koľko vzalo dát.
- Na train sú skoro rovnaké (0,973 vs 0,972).
- **R² v zhlukoch je nižšie než celkové**, lebo vo vnútri zhluku sa CO mení menej (R² sa počíta voči rozptylu v danej skupine).
- **Zhluk 3** má najväčšiu chybu (RMSE 0,49), lebo má najviac vysokých koncentrácií, ktoré modely podhodnocujú už v časti 2.5.

---

## Otázky a odpovede

**Prečo K-means?** Je zo cvičenia 6, je jednoduchý a dá sa ním priradiť aj nová (testovacia) hodina cez `predict`.

**Prečo k = 5, keď zadanie chce aspoň 3?** Z k = 3 až 6 malo najvyššie silhouette skóre.

**Prečo nie je CO v zhlukovaní?** Zadanie to zakazuje a zhluky by boli rozdelené podľa výsledku, ktorý chceme predpovedať.

**Ako ste priradili testovacie dáta k zhlukom?** `kmeans.predict` priradí každú testovaciu hodinu k najbližšiemu stredu naučenému na train.

**Prečo zhluky nepomohli?** Menej dát na model a podobný vzťah medzi senzormi a CO vo všetkých zhlukoch.

**Je silhouette 0,26 dobré?** Nie, je nízke. Dáta nemajú výrazné prirodzené zhluky, väčšinu štruktúry tvoria one-hot stĺpce obdobia.
