"""
Side layer: datasets as estimator inputs. One adapter per dataset (b1.py) returns a Recording; preprocessing.py turns
its sensor log into Inputs. The truth stays in Recording.truth, which preprocessing never receives.
"""
