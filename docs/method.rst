Method Overview
===============

AGREE formulates ensemble spatial domain identification as adaptive graph
reconciliation. It takes multiple base partitions of the same spots or cells
together with their spatial coordinates and returns unified, reconciled spatial
domains. Each cluster in a base partition is retained as a candidate
spatial-domain hypothesis.

The framework comprises five modules:

1. **Unsupervised reliability calibration and candidate-domain association
   encoding** estimates source-partition reliability from ensemble-wide NMI
   concordance and encodes the reliability-weighted candidate-domain
   association.
2. **Dual-view relational fusion and reconciliation graph construction**
   combines cross-partition membership correspondence with tissue-space
   organization to construct the candidate-domain reconciliation graph.
3. **Higher-order domain-context modeling** uses weighted random walks and
   Skip-gram learning to capture direct and multi-hop relationships among
   candidate domains.
4. **Membership-mediated spot projection and consensus formation** projects
   reconciled candidate-domain representations to spots and applies
   agglomerative clustering to obtain initial consensus domains.
5. **Resolution-aware spatial refinement** uses dataset-scaled neighborhoods
   and support-constrained relabeling to produce the final reconciled spatial
   domains.
