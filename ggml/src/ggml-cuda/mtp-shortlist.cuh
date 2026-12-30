#pragma once

#include "common.cuh"

bool ggml_cuda_internal_mtp_sign_build_supported(const ggml_tensor * op);
void ggml_cuda_internal_mtp_sign_build(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_mtp_sign_shortlist_supported(const ggml_tensor * op);
void ggml_cuda_internal_mtp_sign_shortlist(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_mtp_gather_gemv_supported(const ggml_tensor * op);
void ggml_cuda_internal_mtp_gather_gemv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_mtp_shortlist_topk_supported(const ggml_tensor * op);
void ggml_cuda_internal_mtp_shortlist_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_mtp_unpack_topk_ids_supported(const ggml_tensor * op);
void ggml_cuda_internal_mtp_unpack_topk_ids(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_dspark_markov_build_supported(const ggml_tensor * op);
void ggml_cuda_internal_dspark_markov_build(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_mtp_sign_scores_supported(const ggml_tensor * op);
void ggml_cuda_internal_mtp_sign_scores(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_dspark_joint_shortlist_supported(const ggml_tensor * op);
void ggml_cuda_internal_dspark_joint_shortlist(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
