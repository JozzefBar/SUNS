# eda.py: EDA, päť vzťahov v dátach (bonus 1 b)

**Bod zadania:** nepovinná EDA. Pravidlá zo zadania 1, ktoré sa pri hodnotení EDA používajú:
- aspoň 5 vzťahov,
- grafy so slovným popisom,
- nie 5-krát ten istý typ grafu,
- nie všetky vzťahy voči cieľovej premennej.

**Dokumentácia:** sekcia 5.1 (obr. 13).
**Graf:** `eda.png`, jeden obrázok s 5 grafmi v mriežke 2 × 3 (šiesty panel je vypnutý, riadok 56).

---

## Aké dáta (riadok 11)

```python
df = remove_outliers(load_data())
```

- **Bez duplikátov a bez teploty nad 40 °C**, ale **ešte s chýbajúcimi hodnotami** a **pred kódovaním**.
- Chýbajúce `co` sú tu potrebné pre graf 4 (kedy chýba).
- `season` je tu ešte text, takže sa dá použiť ako farba v legende.
- Pandas pri priemeroch a mediánoch NaN preskakuje sám, ostatné grafy tak fungujú bez problémov.

---

## Päť vzťahov

| # | Riadky | Vzťah | Typ grafu | Voči `co`? |
|---|---|---|---|---|
| 1 | 14–22 | CO podľa hodiny, pracovný deň vs víkend | čiarový | áno |
| 2 | 24–29 | CO podľa mesiaca | boxplot | áno |
| 3 | 31–38 | teplota a vlhkosť, farba = obdobie | bodový | nie |
| 4 | 40–47 | podiel hodín bez `co` podľa mesiaca | stĺpcový | nie (chýbanie, nie hodnota) |
| 5 | 49–54 | odozva `sensor_no2` a teplota | hexbin (hustota) | nie |

### 1. CO podľa hodiny, pracovný deň vs víkend
- **Kód:** `weekday.isin([0, 6])` označí víkend (0 = nedeľa, 6 = sobota podľa popisu stĺpca). `groupby([hour, weekend]).mean().unstack()` dá tabuľku 24 × 2 a z nej sú dve čiary.
- **Čo vidno:**
  - Cez pracovné dni sú dva vrcholy, o 9:00 (3,53 mg/m³) a o 19:00 (4,23 mg/m³).
  - Cez víkend ranný vrchol skoro chýba (o 9:00 len 1,65) a večer je maximum 2,48.
  - V noci 0:00 až 2:00 je CO naopak vyššie cez víkend, ľudia sú v piatok a sobotu večer dlhšie vonku.
- **Výklad:** CO pochádza hlavne z dopravy a ľudia cestujú do práce a z práce.

### 2. CO podľa mesiaca
- **Kód:** `sns.boxplot(x="month", y="co")`. Krabica = medzi 1. a 3. kvartilom, čiara v nej = medián, body = hodnoty nad „fúzmi“ (1,5 × IQR).
- **Čo vidno:**
  - V auguste je medián najnižší (1,2 mg/m³).
  - Od októbra do decembra je medián 2,3 až 2,5 a sú tam aj najvyššie hodnoty (max 11,9 v novembri).
- **Výklad (opatrne, ako hypotéza):** menšia doprava cez letné prázdniny, na jeseň a v zime kúrenie.

### 3. Teplota a vlhkosť podľa ročného obdobia
- **Kód:** `sns.scatterplot(..., hue="season")`, `hue_order` drží farby v poradí zima, jar, leto, jeseň.
- **Čo vidno:**
  - Korelácia −0,56, teplejšie hodiny sú suchšie.
  - Obdobia sú posunuté po osi teploty (zima vľavo, leto vpravo).
  - Jar a jeseň sa prekrývajú, ale jeseň je pri rovnakej teplote vlhkejšia.

### 4. Hodiny bez nameraného CO podľa mesiaca
- **Kód:** `df["co"].isna().groupby(month).mean() * 100` je podiel chýbajúcich hodín v percentách.
- **Čo vidno:**
  - Október 47,2 % a august 36,0 %.
  - Február len 1,3 % a marec 3,0 %.
- **Prečo je to dôležité:** po zmazaní riadkov bez `co` (časť 1.3) sú október a august v dátach zastúpené menej. Je to súvislosť s rozhodnutím pri čistení dát.

### 5. Odozva senzora NO2 a teplota
- **Kód:** `hexbin` delí rovinu na šesťuholníky a farba je počet bodov. Pri tisícoch bodov je to čitateľnejšie než bodový graf.
- **Čo vidno:** odozva `sensor_no2` stúpa s teplotou (korelácia 0,57).
- **Výklad:** z dát sa nedá rozlíšiť, či teplota ovplyvňuje samotný senzor, alebo je v teple vo vzduchu viac NO2. Súvisí to s časťou 4: teplota s `co` priamo nekoreluje, a predsa modelu pomohla.

---

## Otázky a odpovede

**Prečo nie sú všetky grafy voči CO?** Zadanie 1 to hodnotilo nižšie. Vzťahy 3, 4 a 5 sú medzi inými stĺpcami alebo o chýbaní dát.

**Prečo EDA na dátach pred kódovaním?** Aby bolo ročné obdobie ako text (čitateľná legenda) a aby sa dalo skúmať aj chýbajúce `co`.

**Prečo hexbin?** Pri 9 000 bodoch sa bodový graf zleje do jednej škvrny, hexbin ukáže hustotu.
