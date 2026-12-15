# When benchmark accuracy depends on the reference simulation

**Geo-FNO Elasticity · 64 geometries · 15 December 2026**

Neural operators are commonly evaluated against numerical simulations treated as ground truth. But what happens when we refine those simulations? On the Geo-FNO Elasticity dataset, a 17.18% error advantage between two trained models shrinks to just 0.48%, without changing a single prediction.

Two LinearNO checkpoints made predictions at the same 972 locations on each geometry. We kept every prediction fixed and changed which numerical solution it was scored against.

| Stress reference | HiPRL error | Efradeca error | Relative advantage for HiPRL | Cases won by HiPRL |
| --- | ---: | ---: | ---: | ---: |
| Archived labels | 0.6103% | 0.7369% | 17.18% | 64/64 |
| Refined, graded mesh | 3.1949% | 3.2102% | 0.48% | 39/64 |
| Refined, uniform mesh | 3.1949% | 3.2104% | 0.49% | 39/64 |

**The gap narrowed. The mean ordering stayed the same.** The adjusted interval for the refined gap includes zero. A numerical shift common to both models can explain much of the narrowing.

The archived labels remain a useful target for reproducing that simulation. The size of an improvement against those labels may tell us little about its size against a finer solve. Both refined solutions share an inferred material law. Neither establishes physical ground truth.

[Methods, uncertainty and inputs](METHODS.md) · [Case scores](scores.csv) · [Reference checks](references.csv)

Run `python3 audit.py` with NumPy to check the table. The [CPU replay](replay/run.py) rebuilds the two predictions and both references from public inputs.

---

Research note directed by Jakob Schwarzmaier. OpenAI’s GPT-6.3 Astra implemented the audit, checked the calculations and drafted the note. No external peer review.
