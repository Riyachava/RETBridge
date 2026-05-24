# RET-Bridge (minimal codebase skeleton)

This is a minimal, self-contained skeleton of the RET-Bridge codebase, tailored to:

- ODIR-5K (fundus, multi-label)
- APTOS-2019 (fundus, DR grading)
- OCT2017 (OCT, 4-class)
- DRIVE (vessel segmentation utility)

The current implementation uses **placeholder encoders** for FLAIR and MIRAGE.
They produce correctly shaped features so that the heterogeneous graph pipeline
and losses are testable on CPU/GPU. To make this research-grade, replace:

- `FlairFundusEncoder` / `FlairTextEncoder` with the actual FLAIR retina VLM
- `MirageOCTEncoder` with the actual MIRAGE OCT FM

and wire in the real preprocessing / transforms as per their repos.
