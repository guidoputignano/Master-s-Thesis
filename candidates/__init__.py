"""Candidate model structures of Supplementary Table S3 and Note S3 (twelve rows, a to g5).

This directory is separate from the conditioning package: conditioning never imports it. Rows a and
b use the conditioning package itself (the selected model and its tanh-switch variant); the other
rows carry their own model code, each module saying where it comes from. See README.md.

Modules
-------
footing   the data every row is fitted to (98 training values, 4 held-out values) and the sub-stepping
rows      the registry: one entry per table row (problem factory, parameter names, bounds, numerics)
row_*     the model of each row
fit_row   the refit of one row (minutes to tens of minutes per row, see README.md)
check     the forward check: chi2 and held-out rms z at each row's stored optimum against the table
"""
