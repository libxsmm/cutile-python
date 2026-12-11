// SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights
// reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include "PreparePrefetch.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/TileIRToMLIR/Passes.h"
#include "mlir/Conversion/VectorToXeGPU/VectorToXeGPU.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Pipelines/Passes.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/GPU/Transforms/XeVM/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/Utils/XeGPUUtils.h"
#include "mlir/LowerVectorScan.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVM/XeVM/Target.h"
#include "mlir/Target/LLVMIR/Dialect/GPU/GPUToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/XeVM/XeVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/compiler.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/TargetSelect.h"
#include <algorithm>
#include <array>
#include <mutex>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <ocloc_api.h>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace cutile {

const char *const backendName = "xpu";

// libocloc does not document thread safety.
static std::mutex oclocMutex;
static constexpr char xevmTriple[] = "spirv64-unknown-unknown";
static constexpr unsigned xevmOptLevel = 2;

static mlir::Value buildFlatView(mlir::OpBuilder &builder, mlir::Location loc,
                                 mlir::Value ranked,
                                 mlir::MemRefType flatType) {
  using namespace mlir;
  auto metadata =
      memref::ExtractStridedMetadataOp::create(builder, loc, ranked);
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);
  // Launcher strides are nonnegative, so the last element determines the span.
  Value extent = one;
  Value empty;
  for (auto [size, stride] :
       llvm::zip_equal(metadata.getSizes(), metadata.getStrides())) {
    Value last = arith::SubIOp::create(builder, loc, size, one);
    Value span = arith::MulIOp::create(builder, loc, last, stride);
    extent = arith::AddIOp::create(builder, loc, extent, span);
    Value isEmpty = arith::CmpIOp::create(builder, loc,
                                          arith::CmpIPredicate::eq, size, zero);
    if (empty)
      isEmpty = arith::OrIOp::create(builder, loc, empty, isEmpty);
    empty = isEmpty;
  }
  if (empty)
    extent = arith::SelectOp::create(builder, loc, empty, zero, extent);
  return memref::ReinterpretCastOp::create(
      builder, loc, flatType, metadata.getBaseBuffer(), metadata.getOffset(),
      {extent}, {builder.getIndexAttr(1)});
}

static void prepareArrayArguments(mlir::ModuleOp module,
                                  const std::vector<int> &ranks) {
  module.walk([&](mlir::gpu::GPUFuncOp function) {
    if (!function.isKernel())
      return;
    uint64_t expected = 0;
    for (int rank : ranks) {
      expected += rank < 0 ? 1 : 1 + 2 * uint64_t(rank);
    }
    if (function.getNumArguments() != expected)
      throw std::invalid_argument(
          "XPU parameters do not match the kernel signature");
    mlir::OpBuilder builder = mlir::OpBuilder::atBlockBegin(&function.front());
    unsigned index = 0;
    for (int rank : ranks) {
      auto argument = function.getArgument(index++);
      if (rank < 0)
        continue;
      unsigned metadataStart = index;
      index += 2 * rank;
      auto type = mlir::dyn_cast<mlir::UnrankedMemRefType>(argument.getType());
      if (!type)
        throw std::invalid_argument(
            "expected an unranked array parameter before promotion");
      auto flatType = mlir::MemRefType::get(
          {mlir::ShapedType::kDynamic}, type.getElementType(),
          mlir::StridedLayoutAttr::get(module.getContext(),
                                       mlir::ShapedType::kDynamic, {1}),
          type.getMemorySpace());
      llvm::SmallVector<mlir::memref::CastOp> flatCasts;
      if (!llvm::all_of(argument.getUsers(), [&](mlir::Operation *user) {
            auto cast = mlir::dyn_cast<mlir::memref::CastOp>(user);
            if (!cast || cast.getType() != flatType ||
                !llvm::all_of(cast->getUsers(), [](mlir::Operation *access) {
                  return mlir::isa<mlir::vector::GatherOp,
                                   mlir::vector::ScatterOp>(access);
                }))
              return false;
            flatCasts.push_back(cast);
            return true;
          }))
        continue;

      llvm::SmallVector<mlir::OpFoldResult> sizes, strides;
      for (int dim = 0; dim < 2 * rank; ++dim) {
        auto value = mlir::arith::IndexCastOp::create(
            builder, function.getLoc(), builder.getIndexType(),
            function.getArgument(metadataStart + dim));
        (dim < rank ? sizes : strides).push_back(value.getResult());
      }
      llvm::SmallVector<int64_t> dynamic(rank, mlir::ShapedType::kDynamic);
      auto ranked = mlir::MemRefType::get(
          dynamic, type.getElementType(),
          mlir::StridedLayoutAttr::get(module.getContext(), 0, dynamic),
          type.getMemorySpace());
      auto view = mlir::memref::ReinterpretCastOp::create(
          builder, function.getLoc(), ranked, argument, builder.getIndexAttr(0),
          sizes, strides);
      if (!flatCasts.empty()) {
        auto flat = buildFlatView(builder, function.getLoc(), view, flatType);
        for (auto cast : flatCasts) {
          cast.getResult().replaceAllUsesWith(flat);
          cast.erase();
        }
      }
    }
  });
}

void registerBackendTranslations(mlir::DialectRegistry &registry) {
  mlir::registerGPUDialectTranslation(registry);
  mlir::registerXeVMDialectTranslation(registry);
  mlir::xevm::registerXeVMTargetInterfaceExternalModels(registry);
}

void registerBackendPasses() {
  mlir::gpu::registerGPUToXeVMPipeline();
  LLVMInitializeSPIRVTargetInfo();
  LLVMInitializeSPIRVTarget();
  LLVMInitializeSPIRVTargetMC();
  LLVMInitializeSPIRVAsmPrinter();
}

static mlir::OwningOpRef<mlir::ModuleOp>
lowerKernel(Compilation &compilation, llvm::StringRef bytecode,
            const std::array<int32_t, 3> &block, bool assumeInBounds,
            const std::string &opLevel, const std::string &chip,
            const std::string &dumpPath, const std::vector<int> &ranks) {
  auto module = compilation.readTileIR(bytecode);
  compilation.lowerTileIR(
      *module,
      "assume-in-bounds=" + std::string(assumeInBounds ? "true" : "false") +
          " known-block-size=" + std::to_string(block[0]) + "," +
          std::to_string(block[1]) + "," + std::to_string(block[2]),
      [](mlir::OpPassManager &pm) {
        pm.addPass(cutile::createLowerVectorScanPass());
      });
  prepareArrayArguments(*module, ranks);
  mlir::PassManager promotion(&compilation.context);
  promotion.addPass(mlir::createConvertMemrefArgsToRankedMemrefPass(
      {mlir::MemrefArgRemovalMode::AssumedMemrefDependent}));
  compilation.run(*module, promotion);
  module->walk([&](mlir::gpu::GPUFuncOp function) {
    if (!function.isKernel())
      return;
    auto types = function.getArgumentTypes();
    if (types.size() != ranks.size() ||
        !llvm::all_of(llvm::zip_equal(types, ranks), [](auto entry) {
          auto [type, rank] = entry;
          auto memref = mlir::dyn_cast<mlir::MemRefType>(type);
          return rank < 0 ? !mlir::isa<mlir::BaseMemRefType>(type)
                          : memref && memref.getRank() == rank;
        }))
      throw std::invalid_argument("XPU backend: array accesses cannot be "
                                  "represented by the ranked-memref ABI");
  });
  if (!dumpPath.empty())
    writeFile(dumpPath, printModule(*module));
  if (chip.empty() || !llvm::all_of(chip, [](char character) {
        return llvm::isAlnum(character) || character == '-' ||
               character == '_' || character == '.';
      }))
    throw std::invalid_argument("XPU backend: expected a single ocloc target");
  if (opLevel != "workgroup" && opLevel != "subgroup" && opLevel != "lane")
    throw std::invalid_argument("XPU backend: invalid XeGPU operation level");
  return module;
}

static void lowerToWorkgroupXeGPU(Compilation &compilation,
                                  mlir::ModuleOp module,
                                  const std::string &opLevel,
                                  const std::string &chip) {
  if (opLevel != "workgroup")
    throw std::invalid_argument(
        "XPU backend: prefetching requires the workgroup XeGPU level");
  mlir::PassManager preparation(&compilation.context);
  preparation.addPass(mlir::createCSEPass());
  mlir::GpuXeVMAttachTargetOptions target;
  target.moduleMatcher = "";
  target.triple = xevmTriple;
  target.chip = chip;
  target.optLevel = xevmOptLevel;
  target.cmdOptions = "";
  preparation.addPass(mlir::createGpuXeVMAttachTarget(std::move(target)));
  preparation.addPass(mlir::createLowerAffinePass());
  preparation.addNestedPass<mlir::func::FuncOp>(
      mlir::createGpuAsyncRegionPass());
  preparation.addNestedPass<mlir::ModuleOp>(mlir::createCSEPass());
  preparation.addNestedPass<mlir::gpu::GPUModuleOp>(
      mlir::createConvertVectorToXeGPU());
  compilation.run(module, preparation);
}

using Tile = std::array<int32_t, 2>;
using TileOverrides = std::vector<std::array<int32_t, 3>>;
using LayoutConfig = std::tuple<Tile, TileOverrides, TileOverrides>;

static bool storesDpasResult(mlir::xegpu::StoreNdOp store,
                             mlir::xegpu::DpasOp dpas, mlir::scf::ForOp loop) {
  using namespace mlir;
  SmallVector<Value> pending{store.getValue()};
  llvm::SmallDenseSet<Value> visited;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (value == dpas.getResult())
      return true;
    if (!visited.insert(value).second)
      continue;
    auto vectorType = dyn_cast<VectorType>(value.getType());
    if (!vectorType || vectorType.getShape() != dpas.getResultType().getShape())
      continue;
    Operation *producer = value.getDefiningOp();
    if (producer == loop.getOperation())
      pending.push_back(loop.getBody()->getTerminator()->getOperand(
          cast<OpResult>(value).getResultNumber()));
    else if (producer && producer->hasTrait<OpTrait::Elementwise>())
      llvm::append_range(pending, producer->getOperands());
  }
  return false;
}

static mlir::FailureOr<PrefetchLayouts>
applyDpasLayout(mlir::ModuleOp module, const LayoutConfig &config) {
  using namespace mlir;
  constexpr Tile dpasTileA{8, 16};
  constexpr Tile dpasTileB{16, 16};
  constexpr Tile dpasTileCD{8, 16};
  const auto &[subgroupTile, loadTiles, prefetchTiles] = config;
  SmallVector<xegpu::DpasOp> contractions;
  SmallVector<xegpu::StoreNdOp> stores;
  module.walk([&](xegpu::DpasOp op) { contractions.push_back(op); });
  module.walk([&](xegpu::StoreNdOp op) { stores.push_back(op); });
  if (!llvm::hasSingleElement(contractions) || !llvm::hasSingleElement(stores))
    return failure();
  auto dpas = contractions.front();
  auto store = stores.front();
  auto lhsShape = dpas.getLhsType().getShape();
  auto resultShape = dpas.getResultType().getShape();
  if (lhsShape.size() != 2 || dpas.getRhsType().getRank() != 2)
    return failure();
  const Tile workgroupTile{static_cast<int32_t>(resultShape[0]),
                           static_cast<int32_t>(resultShape[1])};
  const int32_t kTile = static_cast<int32_t>(lhsShape[1]);
  auto loop = dyn_cast<scf::ForOp>(dpas->getParentOp());
  auto transposeA = dpas.getLhs().getDefiningOp<vector::TransposeOp>();
  auto transposeB = dpas.getRhs().getDefiningOp<vector::TransposeOp>();
  auto isSwap = [](vector::TransposeOp op) {
    return !op || op.getPermutation() == ArrayRef<int64_t>{1, 0};
  };
  if ((transposeA && transposeB) || !isSwap(transposeA) || !isSwap(transposeB))
    return failure();
  auto lhs = transposeA ? transposeA.getVector() : dpas.getLhs();
  auto rhs = transposeB ? transposeB.getVector() : dpas.getRhs();
  auto loadA = lhs.getDefiningOp<xegpu::LoadNdOp>();
  auto loadB = rhs.getDefiningOp<xegpu::LoadNdOp>();
  if (!loop || !loadA || !loadB || loadA.getTransposeAttr() ||
      loadB.getTransposeAttr() ||
      !dpas.getLhsType().getElementType().isBF16() ||
      !dpas.getResultType().getElementType().isF32() ||
      !store.getValueType().getElementType().isBF16())
    return failure();
  auto descA = loadA.getTensorDesc().getDefiningOp<xegpu::CreateNdDescOp>();
  auto descB = loadB.getTensorDesc().getDefiningOp<xegpu::CreateNdDescOp>();
  if (!descA || !descB || descA.getSource() == descB.getSource())
    return failure();
  if (!storesDpasResult(store, dpas, loop))
    throw std::runtime_error("XPU backend: xegpu_layout requires a store "
                             "derived from the DPAS result");

  auto *context = module.getContext();
  auto layout = [context](ArrayRef<int32_t> grid, ArrayRef<int32_t> data,
                          ArrayRef<int32_t> inst = {}) {
    auto dims = [context](ArrayRef<int32_t> values) {
      return values.empty() ? DenseI32ArrayAttr()
                            : DenseI32ArrayAttr::get(context, values);
    };
    return xegpu::LayoutAttr::get(context, dims(grid), dims(data), dims(inst),
                                  {}, {}, {});
  };
  auto grid = [](Tile parent, Tile child) -> Tile {
    return {parent[0] / child[0], parent[1] / child[1]};
  };
  auto physical = [](Tile tile, bool transposed) -> Tile {
    return transposed ? Tile{tile[1], tile[0]} : tile;
  };
  constexpr Tile transposeLoadTile{16, 16};
  auto divides = [](Tile child, Tile parent) {
    return child[0] > 0 && child[1] > 0 && parent[0] % child[0] == 0 &&
           parent[1] % child[1] == 0;
  };
  if (!divides(subgroupTile, workgroupTile) ||
      !divides(dpasTileCD, subgroupTile))
    throw std::invalid_argument(
        "XPU backend: invalid xegpu_layout subgroup_tile");
  const Tile subgroupGrid = grid(workgroupTile, subgroupTile);
  constexpr int64_t subgroupSize = 16;
  auto launchedSubgroups =
      xegpu::getNumSubgroupsFromBlockSize(dpas, subgroupSize);
  if (failed(launchedSubgroups) ||
      int64_t(subgroupGrid[0]) * subgroupGrid[1] != *launchedSubgroups)
    throw std::invalid_argument("XPU backend: xegpu_layout subgroup grid must "
                                "match the launch block size");
  const Tile subgroupA{subgroupTile[0], kTile};
  const Tile subgroupB{kTile, subgroupTile[1]};
  const int32_t loadK = kTile % 32 == 0 ? 32 : 16;
  Tile loadTileA =
      transposeA ? transposeLoadTile : Tile{transposeB ? 16 : 8, loadK};
  Tile loadTileB = transposeB
                       ? transposeLoadTile
                       : Tile{loadK, std::min<int32_t>(32, subgroupTile[1])};
  const int64_t argumentA = getKernelArgumentIndex(descA.getSource());
  const int64_t argumentB = getKernelArgumentIndex(descB.getSource());
  auto applyTiles = [&](const TileOverrides &tiles, llvm::StringRef option,
                        auto &tileA, auto &tileB) {
    for (auto [argument, rows, cols] : tiles) {
      if (argument < 0 || (argument != argumentA && argument != argumentB))
        throw std::invalid_argument("XPU backend: " + option.str() +
                                    " argument is not a DPAS input");
      if (argument == argumentA)
        tileA = Tile{rows, cols};
      if (argument == argumentB)
        tileB = Tile{rows, cols};
    }
  };
  applyTiles(loadTiles, "load_tiles", loadTileA, loadTileB);
  auto validLoadTile = [&](Tile inst, Tile subgroup, Tile dpas,
                           bool transposed) {
    return inst[0] <= 32 && inst[1] <= 32 &&
           divides(inst, physical(subgroup, transposed)) &&
           divides(physical(dpas, transposed), inst) &&
           (!transposed || inst == transposeLoadTile);
  };
  if (!validLoadTile(loadTileA, subgroupA, dpasTileA, bool(transposeA)) ||
      !validLoadTile(loadTileB, subgroupB, dpasTileB, bool(transposeB)))
    throw std::invalid_argument(
        "XPU backend: instruction tile does not fit the load layout");
  loadA.setLayoutAttr(layout({}, {}, loadTileA));
  loadB.setLayoutAttr(layout({}, {}, loadTileB));
  dpas.setLayoutCdAttr(layout(subgroupGrid, subgroupTile));
  store.setLayoutAttr(layout(subgroupGrid, subgroupTile, dpasTileCD));

  constexpr Tile prefetchInstTile{8, 16};
  std::optional<Tile> prefetchTileA, prefetchTileB;
  applyTiles(prefetchTiles, "prefetch_tiles", prefetchTileA, prefetchTileB);
  auto prefetchLayout = [&](Tile parent, Tile tile, bool transposed) {
    parent = physical(parent, transposed);
    if (tile[0] > 32 || tile[1] > 32 || !divides(tile, parent) ||
        !divides(prefetchInstTile, tile))
      throw std::invalid_argument(
          "XPU backend: prefetch tile does not fit the operand layout");
    const Tile prefetchGrid = grid(parent, tile);
    if (int64_t(prefetchGrid[0]) * prefetchGrid[1] > *launchedSubgroups)
      throw std::invalid_argument(
          "XPU backend: prefetch tile requires too many subgroups");
    return layout(prefetchGrid, tile, prefetchInstTile);
  };
  PrefetchLayouts prefetchLayouts;
  if (prefetchTileA)
    prefetchLayouts[loadA] = prefetchLayout({workgroupTile[0], kTile},
                                            *prefetchTileA, bool(transposeA));
  if (prefetchTileB)
    prefetchLayouts[loadB] = prefetchLayout({kTile, workgroupTile[1]},
                                            *prefetchTileB, bool(transposeB));
  return prefetchLayouts;
}

static std::vector<PrefetchGroup>
preparePrefetch(Compilation &compilation, mlir::ModuleOp module,
                const std::array<int32_t, 3> &block, const std::string &opLevel,
                const std::string &chip,
                llvm::ArrayRef<PrefetchSetting> settings,
                const std::optional<LayoutConfig> &layout) {
  if (layout && (chip != "bmg" || opLevel != "workgroup" || block[1] != 1 ||
                 block[2] != 1))
    throw std::invalid_argument("XPU backend: xegpu_layout currently requires "
                                "BMG workgroup IR and a 1D launch");
  lowerToWorkgroupXeGPU(compilation, module, opLevel, chip);
  hoistPrefetchLoops(module);
  if (!layout)
    return preparePrefetchLoops(module, settings, nullptr);
  auto layouts = applyDpasLayout(module, *layout);
  if (failed(layouts))
    throw std::runtime_error("XPU backend: xegpu_layout currently requires a "
                             "rank-2 BF16 DPAS loop");
  return preparePrefetchLoops(module, settings, &*layouts);
}

static std::string
compileXPU(llvm::StringRef bytecode, const std::array<int32_t, 3> &block,
           bool assumeInBounds, const std::string &opLevel, bool largeRegisters,
           const std::string &chip, const std::string &dumpPath,
           const std::vector<int> &ranks,
           const std::optional<std::vector<PrefetchSetting>> &prefetch,
           const std::optional<LayoutConfig> &layout) {
  Compilation compilation;
  auto module = lowerKernel(compilation, bytecode, block, assumeInBounds,
                            opLevel, chip, dumpPath, ranks);
  if (prefetch || layout)
    preparePrefetch(compilation, *module, block, opLevel, chip,
                    prefetch ? llvm::ArrayRef(*prefetch)
                             : llvm::ArrayRef<PrefetchSetting>(),
                    layout);
  std::string pipeline =
      "gpu-lower-to-xevm-pipeline{enable-vector-to-xegpu=" +
      std::string(prefetch || layout ? "false" : "true") +
      " use-64bit-index=true binary-format=skip xegpu-op-level=" + opLevel +
      " zebin-chip=" + chip + " zebin-triple=" + xevmTriple +
      " opt-level=" + std::to_string(xevmOptLevel) +
      " xevm-module-matcher= igc-cmd-options=}";
  mlir::GpuModuleToBinaryPassOptions binaryOptions;
  if (largeRegisters)
    binaryOptions.cmdOptions = "-ze-opt-large-register-file";
  mlir::PassManager pm(&compilation.context);
  {
    llvm::raw_string_ostream errors(compilation.diagnostics);
    if (failed(mlir::parsePassPipeline(pipeline, pm, errors)))
      compilation.fail("constructing the XeVM pipeline");
  }
  compilation.run(*module, pm);
  mlir::PassManager serialization(&compilation.context);
  serialization.addPass(
      mlir::createGpuModuleToBinaryPass(std::move(binaryOptions)));
  {
    std::lock_guard<std::mutex> guard(oclocMutex);
    compilation.run(*module, serialization);
  }
  auto binaries = module->getOps<mlir::gpu::BinaryOp>();
  if (!llvm::hasSingleElement(binaries))
    throw std::runtime_error("cuTile compiler: expected a single gpu.binary");
  auto objects = (*binaries.begin()).getObjects();
  if (objects.size() != 1)
    throw std::runtime_error("cuTile compiler: expected a single GPU object");
  return mlir::cast<mlir::gpu::ObjectAttr>(objects[0])
      .getObject()
      .getValue()
      .str();
}

static std::vector<PrefetchGroup>
prefetchGroupsXPU(llvm::StringRef bytecode, const std::array<int32_t, 3> &block,
                  bool assumeInBounds, const std::string &opLevel,
                  const std::string &chip, const std::vector<int> &ranks,
                  const std::optional<LayoutConfig> &layout) {
  Compilation compilation;
  auto module = lowerKernel(compilation, bytecode, block, assumeInBounds,
                            opLevel, chip, "", ranks);
  return preparePrefetch(compilation, *module, block, opLevel, chip, {},
                         layout);
}

static std::string compilerIdentity() {
  std::lock_guard<std::mutex> guard(oclocMutex);
  std::string identity;
  const char *queries[][3] = {{"ocloc", "--version", nullptr},
                              {"ocloc", "query", "IGC_REVISION"}};
  for (auto &args : queries) {
    uint32_t count = 0;
    uint8_t **data = nullptr;
    uint64_t *lengths = nullptr;
    char **names = nullptr;
    auto cleanup = llvm::scope_exit(
        [&] { oclocFreeOutput(&count, &data, &lengths, &names); });
    int result =
        oclocInvoke(args[2] ? 3 : 2, args, 0, nullptr, nullptr, nullptr, 0,
                    nullptr, nullptr, nullptr, &count, &data, &lengths, &names);
    std::string output;
    for (uint32_t i = 0; i < count; ++i) {
      output += names[i];
      output.append(reinterpret_cast<const char *>(data[i]), lengths[i]);
    }
    if (result != OCLOC_SUCCESS)
      throw std::runtime_error(
          "cuTile compiler: libocloc version query failed\n" + output);
    identity += output;
  }
  return identity;
}

void bindBackend(nanobind::module_ &module) {
  namespace nb = nanobind;
  using namespace nb::literals;
  module.def(
      "compile_xpu",
      [](nb::bytes bytecode, const std::array<int32_t, 3> &block,
         bool assumeInBounds, const std::string &opLevel, bool largeRegisters,
         const std::string &chip, const std::string &dumpPath,
         const std::vector<int> &ranks,
         const std::optional<std::vector<PrefetchSetting>> &prefetch,
         const std::optional<LayoutConfig> &layout) {
        llvm::StringRef input(bytecode.c_str(), bytecode.size());
        std::string binary;
        {
          nb::gil_scoped_release release;
          binary =
              compileXPU(input, block, assumeInBounds, opLevel, largeRegisters,
                         chip, dumpPath, ranks, prefetch, layout);
        }
        return nb::bytes(binary.data(), binary.size());
      },
      "bytecode"_a, "block"_a, "assume_in_bounds"_a, "op_level"_a,
      "large_register_file"_a, "chip"_a, "dump_path"_a, "parameter_ranks"_a,
      "prefetch"_a = nb::none(), "xegpu_layout"_a = nb::none());
  module.def(
      "xpu_prefetch_groups",
      [](nb::bytes bytecode, const std::array<int32_t, 3> &block,
         bool assumeInBounds, const std::string &opLevel,
         const std::string &chip, const std::vector<int> &ranks,
         const std::optional<LayoutConfig> &layout) {
        llvm::StringRef input(bytecode.c_str(), bytecode.size());
        nb::gil_scoped_release release;
        return prefetchGroupsXPU(input, block, assumeInBounds, opLevel, chip,
                                 ranks, layout);
      },
      "bytecode"_a, "block"_a, "assume_in_bounds"_a, "op_level"_a, "chip"_a,
      "parameter_ranks"_a, "xegpu_layout"_a = nb::none());
  module.def("xpu_identity", compilerIdentity,
             nb::call_guard<nb::gil_scoped_release>());
}

} // namespace cutile
