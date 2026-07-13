"""
This is where model training happens.

In PROJECT_ROOT/models, there are different model definitions and forward pass functions. 
For the specific mode, you import that class, and write the training loop in this folder.

In PROJECT_ROOT/data, there are different datasets. Each dataset has a processing script that downloads the dataset and processes it into a unified format. The unified format is needed to merge heterogenous data into an object/dtype that is convenient to load.
A model will be trained separately on each dataset. i.e., 1 model - 5 datasets = 5 different training runs and 5 different models. 

Models will be evaluated on validation sets from each dataset, and also the moral values benchmark saves in PROJECT_ROOT/data/values_benchmark. 
"""