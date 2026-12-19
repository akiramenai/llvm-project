//===- DialectCSEInterface.td - CSE Dialect Interface ------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TRANSFORMS_DIALECTCSEINTERFACE
#define MLIR_TRANSFORMS_DIALECTCSEINTERFACE

include "mlir/IR/Interfaces.td"

def DialectCSEInterface : DialectInterface<"DialectCSEInterface"> {
  let description = [{
    Define an interface to allow dialects to control specific aspects of common
    subexpression elimination behavior for operations they define.
  }];
  let cppNamespace = "::mlir";
  let cppIncludes = ["mlir/Transforms/CSE.h"];

  let methods = [
    InterfaceMethod<[{
        Registered hook to check if operations nested inside `region`, which is
        attached to an operation that is *not* isolated from above, can be
        eliminated in favor of equivalent dominating operations defined outside
        `region`. Returns true by default. Dialects should return false for
        regions that alter the execution semantics of nested operations (for
        example, by predicating or masking them).
      }],
      "bool", "canReuseSubexpressionsFromAbove",
      (ins "::mlir::Region *":$region),
      [{
        return true;
      }]
    >
  ];
}

#endif // MLIR_TRANSFORMS_DIALECTCSEINTERFACE
