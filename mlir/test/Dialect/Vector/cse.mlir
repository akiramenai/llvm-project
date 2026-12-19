// RUN: mlir-opt %s -pass-pipeline='builtin.module(func.func(cse))' -split-input-file | FileCheck %s
// RUN: mlir-opt %s -pass-pipeline='builtin.module(func.func(cse,canonicalize))' -split-input-file | FileCheck %s --check-prefix=CANON

// Regression test for https://github.com/llvm/llvm-project/issues/252053:
// An unmasked `vector.reduction` must not replace an identical
// `vector.reduction` predicated by an enclosing `vector.mask`.

// CHECK-LABEL: func.func @no_cse_unmasked_into_masked_reduction(
//  CHECK-SAME:     %[[V:.*]]: vector<8xi32>, %[[M:.*]]: vector<8xi1>)
//       CHECK:   %[[ALL:.*]] = vector.reduction <add>, %[[V]] : vector<8xi32> into i32
//       CHECK:   %[[MASKED:.*]] = vector.mask %[[M]] { vector.reduction <add>, %[[V]] : vector<8xi32> into i32 } : vector<8xi1> -> i32
//       CHECK:   return %[[ALL]], %[[MASKED]] : i32, i32

// CANON-LABEL: func.func @no_cse_unmasked_into_masked_reduction(
//  CANON-SAME:     %[[V:.*]]: vector<8xi32>, %[[M:.*]]: vector<8xi1>)
//       CANON:   %[[ALL:.*]] = vector.reduction <add>, %[[V]] : vector<8xi32> into i32
//       CANON:   %[[MASKED:.*]] = vector.mask %[[M]] { vector.reduction <add>, %[[V]] : vector<8xi32> into i32 } : vector<8xi1> -> i32
//       CANON:   return %[[ALL]], %[[MASKED]] : i32, i32
func.func @no_cse_unmasked_into_masked_reduction(%v: vector<8xi32>, %m: vector<8xi1>) -> (i32, i32) {
  %all = vector.reduction <add>, %v : vector<8xi32> into i32
  %sum = vector.mask %m {
    vector.reduction <add>, %v : vector<8xi32> into i32
  } : vector<8xi1> -> i32
  return %all, %sum : i32, i32
}

// -----

// Check that a masked reduction nested inside control-flow regions (e.g.
// `scf.if`) also does not reuse an outer dominating unmasked reduction.

// CHECK-LABEL: func.func @no_cse_across_scf_if_into_vector_mask(
//  CHECK-SAME:     %[[V:.*]]: vector<8xi32>, %[[M:.*]]: vector<8xi1>, %[[COND:.*]]: i1)
//       CHECK:   %[[ALL:.*]] = vector.reduction <add>, %[[V]] : vector<8xi32> into i32
//       CHECK:   %[[IF:.*]] = scf.if %[[COND]] -> (i32) {
//       CHECK:     %[[MASKED:.*]] = vector.mask %[[M]] { vector.reduction <add>, %[[V]] : vector<8xi32> into i32 } : vector<8xi1> -> i32
//       CHECK:     scf.yield %[[MASKED]] : i32
//       CHECK:   } else {
//       CHECK:     scf.yield %[[ALL]] : i32
//       CHECK:   }
//       CHECK:   return %[[IF]] : i32
func.func @no_cse_across_scf_if_into_vector_mask(%v: vector<8xi32>, %m: vector<8xi1>, %cond: i1) -> i32 {
  %all = vector.reduction <add>, %v : vector<8xi32> into i32
  %res = scf.if %cond -> (i32) {
    %sum = vector.mask %m {
      vector.reduction <add>, %v : vector<8xi32> into i32
    } : vector<8xi1> -> i32
    scf.yield %sum : i32
  } else {
    scf.yield %all : i32
  }
  return %res : i32
}

// -----

// Check other pure/tensor maskable vector ops (`multi_reduction`, `contract`,
// `outerproduct`, and tensor `transfer_write`) against dominating unmasked ops.

#contraction_accesses = [
  affine_map<(i, j, k) -> (i, k)>,
  affine_map<(i, j, k) -> (k, j)>,
  affine_map<(i, j, k) -> (i, j)>
]
#contraction_trait = {
  indexing_maps = #contraction_accesses,
  iterator_types = ["parallel", "parallel", "reduction"]
}

// CHECK-LABEL: func.func @no_cse_other_maskable_ops(
//       CHECK:   %[[MR_ALL:.*]] = vector.multi_reduction <add>
//       CHECK:   %[[MR_MASK:.*]] = vector.mask %{{.*}} { vector.multi_reduction <add>
//       CHECK:   %[[C_ALL:.*]] = vector.contract
//       CHECK:   %[[C_MASK:.*]] = vector.mask %{{.*}} { vector.contract
//       CHECK:   %[[OP_ALL:.*]] = vector.outerproduct
//       CHECK:   %[[OP_MASK:.*]] = vector.mask %{{.*}} { vector.outerproduct
//       CHECK:   %[[TW_ALL:.*]] = vector.transfer_write
//       CHECK:   %[[TW_MASK:.*]] = vector.mask %{{.*}} { vector.transfer_write
//       CHECK:   return %[[MR_ALL]], %[[MR_MASK]], %[[C_ALL]], %[[C_MASK]], %[[OP_ALL]], %[[OP_MASK]], %[[TW_ALL]], %[[TW_MASK]]
func.func @no_cse_other_maskable_ops(
    %v2d: vector<4x8xf32>, %acc1d: vector<4xf32>, %m2d: vector<4x8xi1>,
    %lhs: vector<4x2xf32>, %rhs: vector<2x4xf32>, %acc2d: vector<4x4xf32>, %m3d: vector<4x4x2xi1>,
    %v4: vector<4xf32>, %m4x4: vector<4x4xi1>,
    %t: tensor<8xf32>, %v8: vector<8xf32>, %m8: vector<8xi1>)
    -> (vector<4xf32>, vector<4xf32>, vector<4x4xf32>, vector<4x4xf32>,
        vector<4x4xf32>, vector<4x4xf32>, tensor<8xf32>, tensor<8xf32>) {
  %c0 = arith.constant 0 : index
  %mr_all = vector.multi_reduction <add>, %v2d, %acc1d [1] : vector<4x8xf32> to vector<4xf32>
  %mr_mask = vector.mask %m2d {
    vector.multi_reduction <add>, %v2d, %acc1d [1] : vector<4x8xf32> to vector<4xf32>
  } : vector<4x8xi1> -> vector<4xf32>

  %c_all = vector.contract #contraction_trait %lhs, %rhs, %acc2d
      : vector<4x2xf32>, vector<2x4xf32> into vector<4x4xf32>
  %c_mask = vector.mask %m3d {
    vector.contract #contraction_trait %lhs, %rhs, %acc2d
        : vector<4x2xf32>, vector<2x4xf32> into vector<4x4xf32>
  } : vector<4x4x2xi1> -> vector<4x4xf32>

  %op_all = vector.outerproduct %v4, %v4, %acc2d : vector<4xf32>, vector<4xf32>
  %op_mask = vector.mask %m4x4 {
    vector.outerproduct %v4, %v4, %acc2d : vector<4xf32>, vector<4xf32>
  } : vector<4x4xi1> -> vector<4x4xf32>

  %tw_all = vector.transfer_write %v8, %t[%c0] {in_bounds = [true]} : vector<8xf32>, tensor<8xf32>
  %tw_mask = vector.mask %m8 {
    vector.transfer_write %v8, %t[%c0] {in_bounds = [true]} : vector<8xf32>, tensor<8xf32>
  } : vector<8xi1> -> tensor<8xf32>

  return %mr_all, %mr_mask, %c_all, %c_mask, %op_all, %op_mask, %tw_all, %tw_mask
      : vector<4xf32>, vector<4xf32>, vector<4x4xf32>, vector<4x4xf32>,
        vector<4x4xf32>, vector<4x4xf32>, tensor<8xf32>, tensor<8xf32>
}

// -----

// Check that two identical `vector.mask` operations with the same mask still
// CSE with each other, while remaining distinct from an unmasked operation and
// from a `vector.mask` with a different mask.

// CHECK-LABEL: func.func @cse_identical_vector_masks(
//  CHECK-SAME:     %[[V:.*]]: vector<8xi32>, %[[M0:.*]]: vector<8xi1>, %[[M1:.*]]: vector<8xi1>)
//       CHECK:   %[[ALL:.*]] = vector.reduction <add>, %[[V]] : vector<8xi32> into i32
//  CHECK-NEXT:   %[[SUM0:.*]] = vector.mask %[[M0]] { vector.reduction <add>, %[[V]] : vector<8xi32> into i32 } : vector<8xi1> -> i32
//  CHECK-NEXT:   %[[SUM1:.*]] = vector.mask %[[M1]] { vector.reduction <add>, %[[V]] : vector<8xi32> into i32 } : vector<8xi1> -> i32
//  CHECK-NEXT:   return %[[ALL]], %[[SUM0]], %[[SUM0]], %[[SUM1]] : i32, i32, i32, i32
func.func @cse_identical_vector_masks(
    %v: vector<8xi32>, %m0: vector<8xi1>, %m1: vector<8xi1>)
    -> (i32, i32, i32, i32) {
  %all = vector.reduction <add>, %v : vector<8xi32> into i32
  %sum0_a = vector.mask %m0 {
    vector.reduction <add>, %v : vector<8xi32> into i32
  } : vector<8xi1> -> i32
  %sum0_b = vector.mask %m0 {
    vector.reduction <add>, %v : vector<8xi32> into i32
  } : vector<8xi1> -> i32
  %sum1 = vector.mask %m1 {
    vector.reduction <add>, %v : vector<8xi32> into i32
  } : vector<8xi1> -> i32
  return %all, %sum0_a, %sum0_b, %sum1 : i32, i32, i32, i32
}
