# Beat the slime mould: railway network designer

Entry for the Beat the Slime Mould bounty (Taskmarket TSK-SKT97R2S).

Run it as the contest asks:

```
python entry.py city.json network.json
```

It needs only numpy and scipy. It uses fixed seeds and counts steps, so two runs give the same output.

## Practice result (kit `python score.py --run entry.py`)

| city | score | track km | people near | detour | cut off |
|---|---|---|---|---|---|
| berlin | 49.3 | 455 | 0.800 | 1.308 | 0.017 |
| madrid | 66.2 | 470 | 0.801 | 1.292 | 0.020 |
| seoul | 62.3 | 686 | 0.800 | 1.316 | 0.009 |
| vienna | 73.3 | 446 | 0.801 | 1.302 | 0.018 |
| warsaw | 121.9 | 514 | 0.801 | 1.271 | 0.007 |

Average 74.6. The slime mould (`blob.py`) scores 129.5. Lowest score wins.

## How it works

1. Start from a minimum spanning tree of the 50 peaks.
2. Greedily add edges between peaks and 800 dense population cells until 80% of people are within 1 km of track.
3. Local search: remove one edge, regrow greedily, keep the change when the network gets shorter.
4. Repair: add chords until mean detour is at most 1.32 and the cut-off share is at most 0.02.
5. Prune edges in several orders, slide degree-2 nodes toward their neighbours, then shortcut them.
