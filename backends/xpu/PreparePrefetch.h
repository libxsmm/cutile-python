// SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights
// reserved.
//
// SPDX-License-Identifier: Apache-2.0

#ifndef CUTILE_XPU_PREPAREPREFETCH_H
#define CUTILE_XPU_PREPAREPREFETCH_H

#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "llvm/ADT/DenseMap.h"
#include <cstdint>
#include <tuple>
#include <vector>

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace cutile {

/// The runtime kernel argument viewed by `source`, or -1.
int64_t getKernelArgumentIndex(mlir::Value source);

using PrefetchGroup = std::tuple<int64_t, int64_t, std::vector<int64_t>,
                                 int64_t, int64_t, int64_t>;
using PrefetchSetting = std::tuple<int64_t, int64_t, bool, int64_t>;
using PrefetchLayouts =
    llvm::DenseMap<mlir::Operation *, mlir::xegpu::LayoutAttr>;

void hoistPrefetchLoops(mlir::ModuleOp module);

std::vector<PrefetchGroup>
preparePrefetchLoops(mlir::ModuleOp module,
                     llvm::ArrayRef<PrefetchSetting> settings,
                     const PrefetchLayouts *layouts);

} // namespace cutile

#endif // CUTILE_XPU_PREPAREPREFETCH_H
