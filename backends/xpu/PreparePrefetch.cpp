// SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights
// reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include "PreparePrefetch.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/XeGPU/Transforms/Transforms.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "llvm/ADT/STLExtras.h"
#include <limits>
#include <stdexcept>
#include <string>

namespace cutile {
using namespace mlir;

int64_t getKernelArgumentIndex(Value source) {
  while (auto view = source.getDefiningOp<ViewLikeOpInterface>())
    source = view.getViewSource();
  auto argument = dyn_cast<BlockArgument>(source);
  if (!argument || !argument.getOwner()->isEntryBlock() ||
      !isa<gpu::GPUFuncOp>(argument.getOwner()->getParentOp()))
    return -1;
  return argument.getArgNumber();
}

void hoistPrefetchLoops(ModuleOp module) {
  module.walk([](scf::ForOp loop) {
    if (!loop.getBody()->getOps<xegpu::LoadNdOp>().empty())
      moveLoopInvariantCode(loop);
  });
}

std::vector<PrefetchGroup>
preparePrefetchLoops(ModuleOp module, ArrayRef<PrefetchSetting> settings,
                     const PrefetchLayouts *layouts) {
  struct Group {
    Value source;
    xegpu::TensorDescType type;
    int64_t loop;
    int64_t tripCount;
    SmallVector<xegpu::LoadNdOp> loads;
  };

  auto getLayout = [&](xegpu::LoadNdOp load) {
    return layouts ? layouts->lookup(load) : xegpu::LayoutAttr();
  };
  SmallVector<Group> groups;
  int64_t loopIndex = 0;
  module.walk<WalkOrder::PreOrder>([&](scf::ForOp loop) {
    std::optional<APInt> trips = loop.getStaticTripCount();
    int64_t tripCount =
        trips ? trips->getLimitedValue(std::numeric_limits<int64_t>::max())
              : -1;
    const size_t first = groups.size();
    for (auto load : xegpu::getPrefetchableLoads(loop, getLayout)) {
      auto desc =
          cast<xegpu::CreateNdDescOp>(load.getTensorDesc().getDefiningOp());
      Value source = desc.getSource();
      auto type = load.getTensorDescType().dropLayouts();
      auto match =
          llvm::find_if(MutableArrayRef<Group>(groups).drop_front(first),
                        [&](const Group &group) {
                          return group.source == source && group.type == type;
                        });
      if (match == groups.end())
        groups.push_back({source, type, loopIndex, tripCount, {load}});
      else
        match->loads.push_back(load);
    }
    ++loopIndex;
  });

  MLIRContext *context = module.getContext();
  auto int64Type = IntegerType::get(context, 64);
  for (auto [index, distance, loopStart, order] : settings) {
    if (index < 0 || index >= int64_t(groups.size()) || distance < 0)
      throw std::invalid_argument(
          "XPU backend: invalid prefetch setting: group " +
          std::to_string(index) + ", distance " + std::to_string(distance) +
          "; the kernel has " + std::to_string(groups.size()) +
          " prefetch groups");
    if (distance == 0)
      continue;
    for (auto load : groups[index].loads) {
      auto policy = xegpu::PrefetchPolicyAttr::get(
          context, IntegerAttr::get(int64Type, distance),
          loopStart ? StringAttr::get(context, "loop_start") : StringAttr(),
          loopStart ? IntegerAttr::get(int64Type, order) : IntegerAttr(),
          getLayout(load));
      load->setAttr("xegpu.prefetch", policy);
    }
  }

  std::vector<PrefetchGroup> found;
  found.reserve(groups.size());
  for (const Group &group : groups) {
    auto shape = group.type.getShape();
    found.emplace_back(group.loop, getKernelArgumentIndex(group.source),
                       std::vector<int64_t>(shape.begin(), shape.end()),
                       group.type.getElementType().getIntOrFloatBitWidth(),
                       group.loads.size(), group.tripCount);
  }
  return found;
}
} // namespace cutile