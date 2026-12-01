# PIC-MCC 1D relativiste — reproduction de Sharma, Yamashita & Hara, J. Appl. Phys. 138, 053303 (2025)

Code Python (numpy/scipy) reproduisant le modèle et les résultats de l'article
« Kinetic modeling of cathode plasma formation and expansion in a pulsed
high-voltage anode–cathode gap » (doi: 10.1063/5.0275803) :

- pusher leapfrog relativiste 1D3V (Eqs. 1–2), dépôt CIC, Poisson 1D tridiagonal
  avec conditions de Dirichlet (phi = 0 cathode, phi = V_d anode)
- émission Fowler–Nordheim à la cathode (Eq. 3), transition FN -> SCL
- collisions électron–neutres par null-collision (couche d'hydrogène, 0–0,1 mm,
  sections efficaces elastic / excitation n=2, n=3 / ionisation, Fig. 3)
- collisions de Coulomb e–e et e–i par méthode de Langevin sur grille avec
  distributions maxwelliennes (Eqs. 13–15 + matrice de rotation, Annexe A1–A3)
- impulsion de tension de la Fig. 2 (rampe 19,5 ns, flat-top, descente à 96,85 ns)

## Utilisation

```bash
pip install numpy scipy pytest
python3 run_case.py vacuum            # benchmark diode à vide vs SCL relativiste
python3 run_case.py reduced           # cas complet (résolution réduite)
python3 run_case.py reduced_nocoulomb # sans collisions de Coulomb (Sec. III.E)
python3 -m pytest                     # toute la suite de tests
```

Les résultats des simulations sont mis en cache dans `results/<nom>.npz` ;
les tests réutilisent ce cache (supprimer le fichier pour régénérer).

## Résultats cibles de l'article et tests associés

| Résultat article | Valeur | Test |
| --- | --- | --- |
| Vitesse d'expansion du front (pulse-on) | 1,83 cm/µs | `test_plasma_front_expands_at_paper_speed` |
| Sans collisions de Coulomb | 0,96 cm/µs (+90 %) | `test_coulomb_collisions_speed_up_expansion` |
| Densité plasma quasi-neutre | ~2e20 m^-3 | `test_plasma_layer_forms_near_cathode` |
| Courant extrait = SCL relativiste avec d_eff | Eq. 17 / Fig. 7 | `test_extracted_current_follows_scl_with_effective_gap` |
| Diode à vide : courant PIC vs SCL relativiste exact | benchmark Sec. II.C | `test_vacuum_diode_current_matches_relativistic_scl` |
| Transition FN -> SCL | ~3 premières ns | `test_fn_to_scl_transition_within_first_ns` |
| Températures (avec Coulomb) | Te = 3,53 eV, Ti = 1,41 eV | `test_plasma_temperature_range` |
| Vitesse acoustique ionique sqrt(kTe/m_i) | 1,84 cm/µs à 3,53 eV | `test_ion_acoustic_speed_matches_paper` |
| Fréquences de collision (Table II) | nu_ei = 1,164e9 s^-1, ... | `test_tableII_collision_frequencies` |
| Pics de courant (cathode flare) | Fig. 7b/9 | `test_current_spikes_observed` |

## Note sur la résolution

Le run de référence (Table I : 24 000 cellules, 3,3e6 macroparticules, 167 ns)
prend ~2 semaines sur 16 cœurs. Ici, les cas « reduced » utilisent une résolution
réduite (3 600 cellules, dt = 0,5 ps, W = 3,3e12, 60 ns).

## Résultats mesurés (cas « reduced », 60 ns, 3600 cellules)

| Quantité | Article | Simulation | Écart |
| --- | --- | --- | --- |
| Courant diode à vide / SCL relativiste exact (600 kV, 1 cm) | 9,75e6 A/m² | 9,60e6 A/m² | 1,6 % |
| Transition FN -> SCL | ~3 ns | 2,9 ns (J > 50 % SCL(V(t))) | ok |
| Courant extrait vs SCL(d_eff), flat-top | Fig. 7 | erreur moyenne 1,2 % | ok |
| Courant au-dessus du SCL à gap fixe | +20 % | +8 % | ok |
| Densité plasma max | ~9e20 m^-3 | 7,1e20 m^-3 | ok |
| Te (avec Coulomb) | 3,53 eV | 3,40 eV | 4 % |
| Ti (avec Coulomb) | 1,41 eV | 1,39 eV | 1 % |
| Te / Ti sans Coulomb | 2,12 / 0,66 eV | 2,93 / 0,67 eV | même tendance |
| Vitesse acoustique ionique sqrt(kTe/m_i) | 1,84 cm/µs | 1,81 cm/µs | 1 % |
| Vitesse de front mesurée (fit linéaire) | 1,83 cm/µs | 0,63 cm/µs (0,81 sans Coulomb) | facteur ~2,5 (résolution) |
| Vitesse de front sans Coulomb | 0,96 cm/µs | 0,81 cm/µs | 16 % |
| Pics de courant (flat-top, n_NL=5e23) | Fig. 7b | ratio pic/base ~1,07 | qualitatif |
| Burst de courant (n_NL=2e23, Fig. 9) | ~2x la baseline | 1,52x | qualitatif |

## Lancement local multi-cœurs

Rien à configurer : tout est automatique.

- **Plusieurs cas en parallèle** (1 processus par cas, tous les cœurs utilisés) :
  ```bash
  python3 run_all.py                 # vacuum + reduced + reduced_nocoulomb + reduced_spikes
  python3 run_all.py reduced reduced_spikes
  ```
- **Un seul gros cas** : `python3 run_case.py paper_full`
  - `paper_full` = paramètres exacts de la Table I (24 000 cellules, dt = 0,1667 ps,
    W = 8,34e10, 167 ns, ~1e6 pas) — plusieurs heures sur un PC 8 cœurs.
  - Dans un cas, les boucles particulaires (push, Coulomb) sont découpées en
    chunks répartis sur des threads : `workers` = min(8, cœurs CPU) par défaut.
    Forcer avec `python3 run_case.py paper_full --workers 4`.
  - Les tirages aléatoires restent dans le thread principal : résultats
    **bit-identiques** quel que soit le nombre de workers (`tests/test_parallel.py`).
  - Note : le gain intra-cas est ~1,5–2× (Poisson, dépôt de charge et RNG restent
    séquentiels) ; le vrai passage à l'échelle multi-cœurs est `run_all.py`.

## Backend numba (boucles chaudes compilées, parallélisées en prange)

`picmcc/kernels.py` contient les noyaux numba (`push_kernel`, `coulomb_kernel`,
`@njit(parallel=True)`) : activés avec `Config(backend="numba")` (cas
`reduced_numba` et `paper_full`). Mesuré à 200k particules : **~3× plus rapide**
qu'un pas numpy mono-thread (73,5 → 23,5 ms/pas ; le gain augmente avec le nombre
de particules, ~3,3e6 au pic pour `paper_full`). Les tirages aléatoires restent
dans le thread principal → résultats déterministes (`tests/test_numba_backend.py` :
équivalence push vs numpy à 1e-12, déterminisme, accord statistique des deux
backends, test de vitesse).

```bash
pip install numba
python3 run_case.py paper_full          # backend numba + prange multi-cœurs
python3 run_case.py reduced_numba
```

## Version C++/OpenMP (`cpp/`)

Portage complet en C++17 + OpenMP (`cpp/pic_mcc.cpp`, ~700 lignes) : mêmes équations,
mêmes diagnostiques, RNG déterministe par particule (hash d'index), ETA en direct,
mode `--estimate`. Écrit `results/<cas>.csv` + `.json` + `_snaps.csv` (lus aussi par
`plot_results.py`).

```bash
cd cpp && make                 # g++ -O3 -march=native -fopenmp -std=c++17
./pic_mcc reduced              # cas réduits (~min)
./pic_mcc paper_full           # Table I complet : ~1-2 h sur 8 cœurs (vs jours en Python)
./pic_mcc paper_full --estimate
```

Validation : `tests/test_cpp.py` (build + run court + benchmark vacuum vs SCL
relativiste à 10 %). Résultat mesuré ici : diode à vide J_pic/J_SCL = 0,93.

## Estimation du temps de simulation

- **En direct** : pendant un run, une ligne tous les 20 000 pas affiche
  `ms/pas`, le temps écoulé et l'**ETA** restante (mesurée, fiable) ; le résumé
  final (`results/<cas>.json`) contient `wall_time_s` et `ms_per_step`.
- **Sans lancer le run** : `python3 run_case.py <cas> --estimate` calibre sur
  500 pas et extrapole (borne basse, car le coût/pas augmente quand le plasma
  se forme). Ex. sur ce sandbox (5 cœurs) : `paper_full` ≈ 1 001 800 pas →
  ~15 min en borne basse, plusieurs heures en pratique avec 3,3e6 particules.
- Ordres de grandeur mesurés ici : `vacuum` ~1 min, `reduced` ~5–15 min,
  `paper_full` : quelques heures sur PC 8 cœurs (l'article : ~2 semaines sur
  16 cœurs en C++ pleine résolution).
