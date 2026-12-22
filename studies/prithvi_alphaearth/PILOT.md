# Pilot inventory check

This is a planning record. No bulk model transfer, frozen production release, encoder run or probe evaluation was performed.

| Live check | Result |
|---|---|
| [Model inventory](https://huggingface.co/ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M/tree/e2f62b3e19890f1a5e225bb123acb4b33df85ef8) | 57 scheduled objects totaling 35,359,888,183 bytes. Includes a 28,447,290,466 byte checkpoint, 24 daily input files, 24 climatology files, six scalers, config and model card. Excludes stations, software, intermediate features and scratch. |
| [Model source](https://github.com/NASA-IMPACT/Prithvi-WxC/tree/79dabfcd17abe77e2d5c696707c0164a04f2ec01) | Source archive and model configuration retrieved. Meteorology and weights checked by inventory only. |
| [Station inventory](https://www.ncei.noaa.gov/pub/data/ghcn/daily/) | GHCN-Daily 3.35-upd-2026122018. 874 eligible 5 degree blocks. 128 selected sites, 69 listing snow depth. |
| Two-site smoke test | Both locations returned 64 AlphaEarth bands at point and buffer scales. One valid MOD44B canopy mean and one null after quality screening. Neither station passed the 95% temperature or snow threshold for 2020. Inventory dates alone do not guarantee valid observations. |

The NOAA inventory snapshot SHA-256 was `6d5df5bb5c4f204591afa00e528df531f914fc48dff797c5540259c62801143c`. Its derived sites.json digest was `a7b2e0f31c6614ff4c480780cd065b5a727996c54d0630d35c507ac91faa096d`. Future live inventories may differ. Use a frozen release for exact comparisons.

The pilot supports development of feature extraction and spatial comparisons. With one date per month and one year, it cannot establish short-event sensitivity or generalization to new years. Dense 2020 requests require an additional pressure file for July 17. A multi-year experiment needs additional converted MERRA-2 data. Plan those separately before making claims about the joint embedding.
