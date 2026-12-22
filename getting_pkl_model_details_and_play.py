import pickle
import numpy as np

with open("clearance_model.pkl", "rb") as f:
    model = pickle.load(f)

print("\n#################################################################################################################\n")
print("\n Printing model : \n")
print(model)
print("\n#################################################################################################################\n")
print("\n Printing type(model) : \n")
print(type(model))
print("\n#################################################################################################################\n")
print("\n Printing dir(model) : \n")
print(dir(model))
print("\n#################################################################################################################\n")
print("\n Printing model feature in numbers [this tells number of inputs model takes] : \n")
print(model.n_features_in_)
print("\n#################################################################################################################\n")
print("\n Printing feature importance for getting weights of features (1 equivalent to 100%): \n")
print(model.feature_importances_)
print("\n#################################################################################################################\n")

#enable this for output model which has classes or classifiers like access_model.pkl has
"""
print("\n Printing classes of model [model outputs these possible classes] : \n")
print(model.classes_)
"""

print("\n#################################################################################################################\n")


#enable this below for clearance model taking 1 input
"""
print("\n Printing output of playing with model to get output behavior : \n")
dummy_input = np.zeros((1, model.n_features_in_))
print(model.predict(dummy_input))
"""

print("\n#################################################################################################################\n")

#enable this below for access model which gives output or classifier basically
"""
print("\n Printing output of playing with model to get output behavior or classifier output [how specific score is handled]: \n")
dummy_score = np.array([[0.5]])
print(model.predict(dummy_score))
"""

print("\n#################################################################################################################\n")

#enable this below for access model which gives output or classifier basically
"""
print("\n Printing output of playing with model to get output behavior(confidence score here) or classifier output: \n")
dummy_score = np.array([[0.5]])
print(model.predict_proba(dummy_score))
"""

print("\n#################################################################################################################\n")



