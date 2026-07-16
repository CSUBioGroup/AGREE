Usage
=====

Import the public API and provide one label vector per base method:

.. code-block:: python

   from AGREE import AGREEConfig, run_agree

   labels = run_agree(
       base_labels_list,
       n_clusters,
       spatial_coords=spatial,
       config=AGREEConfig(),
       method_names=method_names,
   )

See notebooks/02_DLPFC_151671_tutorial.ipynb for the complete DLPFC
reproduction workflow.
