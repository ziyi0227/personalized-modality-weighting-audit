# Amazon-Baby (FREEDOM-preprocessed)
We use the FREEDOM-released preprocessed Amazon-Baby: 4096-d image CNN features
and 384-d sentence-BERT text features (McAuley et al. source data). Download per
the FREEDOM repository instructions, then run
`data/preprocess/prep_amazon_baby.py` (filters users with >=10 interactions;
4,382 users / 6,883 items / 67,060 interactions) to produce inputs in
`./work_amazon_baby`.

Training uses environments 0+1 (80% of the sequence), and testing uses
environment 2. Pair labels are binary observed/unobserved comparisons, not
watch-ratio labels. See [the protocol](../docs/PROTOCOL.md).
