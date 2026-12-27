// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
#include "onecat/ops_gemm.h"

#ifdef __cplusplus
extern "C" {
#endif

// Mistral 5 TP4 greedy proposals only. Input and FP16 finalists use k=3072.
// QPN4 codes and scales use width. Projection is FP16 [width,3072] and
// projected is writable FP16 [m,width]. No aliasing between the two.
OnecatStatus onecat_lm_head_m5_projected(const OnecatLmHeadQpnDesc* desc,
                                        const void* projection, void* projected,
                                        int32_t width, OnecatStream stream);

#ifdef __cplusplus
}
#endif
