# Beat the slime mould: railway entry

`entry.py` reads where people live and designs a railway that serves them.
Run it as `python entry.py city.json network.json`.

How it works, in two sentences: it builds a minimum spanning tree over the
peaks, then greedily adds straight corridors that put the most uncovered
people within 1 km of track for each kilometre of track. It then repairs
cuts and detours by adding short chords, and prunes any track that can be
removed while the coverage, detour and cut-off margins still hold.

Every random step is seeded, so the same city gives the same answer.
It uses only numpy, scipy and networkx (all in requirements.txt).
