Method Overview
===============

AGREE takes multiple base partitions for the same spots or cells as input and
returns one consensus partition.

The current implementation follows six stages:

1. Encode each base partition into integer labels.
2. Estimate partition reliability using average normalized mutual information.
3. Build a weighted graph whose nodes are clusters from all base partitions.
4. Generate weighted random walks over the cluster association graph.
5. Learn DeepWalk cluster embeddings and project them back to spot-level
   representations.
6. Obtain the consensus partition with agglomerative clustering and refine it
   using local spatial support.
