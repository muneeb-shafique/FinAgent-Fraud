# Limitations
- PaySim is synthetic; CTR rules compare `amount * PKR_SCALE_FACTOR` with PKR thresholds. The default factor of 1.0 is an unvalidated demonstration assumption, not a real currency conversion.
- Pakistan context = rules/documents/report format, not real local fraud data.
- Single dataset, small agent evaluation, no real analyst study.
- The training pipeline selects a threshold on validation data to maximize recall subject to a default 0.80 precision floor; validated monetary false-positive/false-negative costs are unavailable.
- The existing XGBoost bundle has not been retrained with this pipeline, and the MLP baseline has no published metrics.
- Regulation PDFs are snapshots; record download dates.
