#!/bin/bash
# Download the m-a-p 1.3B models (same 100B FineWeb-Edu data) into the scratch HF cache
export HF_HOME=/scratch/$USER/hf_cache
for m in m-a-p/transformer_1.3B_baseline m-a-p/1.3B-100B-GatedDeltaNet-pure m-a-p/1.3B-100B-GLA-pure \
         m-a-p/1.3B-100B-DeltaNet-pure m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1; do
  ~/miniconda3/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$m'))"
done
