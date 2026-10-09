"""Machine-learning inference of moire/harmonic parameters from STM images (needs torch).

Workflow (python -m mylattice.ml --help):
    check-config  priors, harmonic structure and the reference (manual) fit
    generate      fixed recipe sets (val/test/benchmarks)
    train         network trained on synthetic images generated on the fly
    evaluate      errors, uncertainty calibration and identifiability on a test set
    refine        differentiable fit of an experimental image (from the NN or a manual fit)
    infer         NN prediction + refinement + reconstruction of an experimental image
"""
