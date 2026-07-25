Installation
============

Clone the repository and enter the project directory:

.. code-block:: bash

   git clone https://github.com/CSUBioGroup/AGREE.git
   cd AGREE

Create the project environment and install the required packages:

.. code-block:: bash

   conda create -n myenv python=3.8.20
   conda activate myenv
   pip install -r requirements.txt

Install AGREE in editable mode:

.. code-block:: bash

   pip install -e .

Alternatively, create the environment from the provided Conda specification:

.. code-block:: bash

   conda env create -f environment.yml
   conda activate myenv

Tutorial data
-------------

The tutorial uses DLPFC slice 151671. Set ``DATA_PATH`` in
``AGREE_tutorial.ipynb`` to the location of the corresponding ``.h5ad`` file
before running the notebook in a new environment.
