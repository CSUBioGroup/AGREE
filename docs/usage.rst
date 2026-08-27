Usage
=====

Import the public API and provide one label vector per base spatial clustering
method:

.. code-block:: python

   from AGREE import AGREEConfig, run_agree

   reconciled_domains = run_agree(
       base_labels_list,
       n_clusters,
       spatial_coords=spatial,
       config=AGREEConfig(),
       method_names=method_names,
   )

See :doc:`AGREE_tutorial` for the complete DLPFC slice 151671 reproduction
workflow, including metric calculation and spatial visualization.
