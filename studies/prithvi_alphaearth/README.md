# A joint land–atmosphere embedding

AlphaEarth already learns from monthly climate data, so the key question is what Prithvi WxC adds. Before building a single environmental embedding, we want to test which surface and atmospheric properties each model captures and whether combining them improves predictions in unfamiliar regions and years.

## Five research questions

- Which layers of the frozen Prithvi WxC encoder yield spatial features we can reliably map to geographic locations?
- Which monthly and annual summaries of those features preserve seasonal variation and short extremes such as heatwaves?
- How should we pair annual AlphaEarth pixels with coarser Prithvi features across diverse climates while retaining local landscape variation?
- With identical linear probes and held-out regions and years, how well can each embedding predict independently measured canopy cover, snow duration, and air temperature extremes? Where do their strengths overlap?
- Under the same evaluation, does concatenating the embeddings improve on either alone and on AlphaEarth paired with simple MERRA-2 summaries?

## What a successful joint embedding could enable

- Researchers could compare distant landscapes by both surface characteristics and atmospheric exposure.
- CUSP could identify combinations of terrain and climate that permafrost surveys undersample.
- Other teams could reuse one compact dataset for new prediction tasks without running both foundation models.
