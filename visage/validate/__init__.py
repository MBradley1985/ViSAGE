"""The validation suite: a run (and its cone) against survey data.

Each check draws one figure of the model beside published observations and
reports a few numbers (the median model/data ratio and, where the data have
errors, chi^2 per degree of freedom).  Nothing is judged and nothing is
tuned: SAGE26 as observers would see it (Paper IV).

    visage --validate run.par [--cone cone.h5] [--validate-out report.pdf]
"""
