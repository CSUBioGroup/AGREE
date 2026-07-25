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

Data availability
-----------------

The datasets used by AGREE are available from
`Zenodo <https://zenodo.org/records/21522593>`_.
