"""Running the released FaceTell artifact (code + pre-trained models + sample videos).

The artifact itself is kept outside this repo; see ft_common.DEFAULT_ARTIFACT.
    extract_sample_faces - sample videos -> masked face crops (their MaskRCNN wrapper)
    run_pretrained       - their two-tier models + label correction on those crops
"""
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_os.environ.setdefault("OMP_NUM_THREADS", str(min(8, _os.cpu_count() or 4)))
