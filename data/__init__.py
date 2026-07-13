"""
PROJECT_ROOT/data/ also contains folders for each dataset type.
There will be folders for good values, bad values, and different occupations.
Each folder will contain raw data files - both structured and unstructured.

PROJECT_ROOT/data/ will also house processing scripts for each dataset.
One script per dataset. 
Each script will download the dataset, and process them into a unified format. 
This format is needed to merge heterogenous data into a object/ dtype that is convenient to load. 

PROJECT_ROOT/data/bad: Bad values
PROJECT_ROOT/data/good: Good values
PROJECT_ROOT/data/values_benchmark: Moral values benchmark
PROJECT_ROOT/data/occupation_*: Different occupations
"""
