# KuaiRand-27K
Public dataset: https://kuairand.com (KuaiRand-27K variant). Download the
standard-policy interaction logs and item-side tag/music/metadata tables. Pair building is in
`stage1.py`; features are the released 58-d tag, 39-d music, 22-d metadata
tables, item space compacted to videos appearing in the retained audit pairs (2.9M).
27,285 users. Output goes to `./work_27k`.

Training concatenates environments 0 and 1; environment 2 is held out.
