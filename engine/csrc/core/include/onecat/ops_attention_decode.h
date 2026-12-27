// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "onecat/ops_attention_mla.h"

#ifdef __cplusplus
extern "C" {
#endif

// q_is_ag_layout bits 0..3 encode layout, 0x10 reuses the owned map.
// Request the compact four-head scorer for supported decode shapes.
#define ONECAT_MLA_INDEX_SLIM 0x20

// Fused DSA decode after a packed split projection. norm is null for dense causal.
OnecatStatus onecat_dsa_decode_prep(const OnecatDcpMqaKvWriteDesc* kv,
                                    const OnecatDsaIndexerPrepDesc* index,
                                    const OnecatLayerNormDesc* norm,
                                    OnecatStream stream);

#ifdef __cplusplus
}
#endif
