/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/micro/kernels/mul.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/mul.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"

#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
#include <arm_mve.h>
#endif

namespace tflite {

namespace {


// V8 exact-shape fastpaths for the Heat-Stroke TCN model.
//
// Supported layouts:
//   Input1/output: [1,900,32] or [1,900,128]
//   Input2:         [1,1,1] or [1,900,1]
//
// Four-lane floating-point MVE implementation.
// All other cases use the original TFLM reference path.

bool HeatstrokeV8MulHasShape(const TfLiteEvalTensor* tensor,
                             int d0, int d1, int d2) {
  return tensor != nullptr &&
         tensor->dims != nullptr &&
         tensor->dims->size == 3 &&
         tensor->dims->data[0] == d0 &&
         tensor->dims->data[1] == d1 &&
         tensor->dims->data[2] == d2;
}

// HEATSTROKE_V8_MUL_FASTPATH_BEGIN
bool HeatstrokeV8MulFloatFastPath(
    const TfLiteMulParams* params,
    const TfLiteEvalTensor* input1,
    const TfLiteEvalTensor* input2,
    TfLiteEvalTensor* output) {
  constexpr int kTimesteps = 900;
  constexpr int kMveLanes = 4;

  if (params == nullptr || params->activation != kTfLiteActNone) {
    return false;
  }

  if (input1 == nullptr || input2 == nullptr || output == nullptr ||
      input1->type != kTfLiteFloat32 ||
      input2->type != kTfLiteFloat32 ||
      output->type != kTfLiteFloat32) {
    return false;
  }

  if (input1->dims == nullptr || input1->dims->size != 3) {
    return false;
  }

  const int channels = input1->dims->data[2];

  if (channels != 32 && channels != 128) {
    return false;
  }

  if (!HeatstrokeV8MulHasShape(input1, 1, kTimesteps, channels) ||
      !HeatstrokeV8MulHasShape(output, 1, kTimesteps, channels)) {
    return false;
  }

  const int kElements = kTimesteps * channels;

  if ((channels % kMveLanes) != 0 ||
      (kElements % kMveLanes) != 0) {
    return false;
  }

  const float* input1_data =
      tflite::micro::GetTensorData<float>(input1);
  const float* input2_data =
      tflite::micro::GetTensorData<float>(input2);
  float* output_data =
      tflite::micro::GetTensorData<float>(output);

  if (input1_data == nullptr || input2_data == nullptr ||
      output_data == nullptr) {
    return false;
  }

  // Scalar broadcast: [1,900,C] * [1,1,1].

  // V32: full element-wise [1,900,C] * [1,900,C].
  // The previous V8 implementation only covered scalar and
  // per-timestep broadcasting.
  if (HeatstrokeV8MulHasShape(input2, 1, kTimesteps, channels)) {
#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
    float amin, amax;
    CalculateActivationRange(params->activation, &amin, &amax);

    const float32x4_t low = vdupq_n_f32(amin);
    const float32x4_t high = vdupq_n_f32(amax);

    for (int i = 0; i < kElements; i += kMveLanes) {
      const float32x4_t va = vldrwq_f32(input1_data + i);
      const float32x4_t vb = vldrwq_f32(input2_data + i);
      float32x4_t vr = vmulq_f32(va, vb);

      vr = vpselq_f32(low, vr, vcmpltq_f32(vr, low));
      vr = vpselq_f32(high, vr, vcmpgtq_f32(vr, high));

      vstrwq_f32(output_data + i, vr);
    }
    return true;
#else
    return false;
#endif
  }

  if (HeatstrokeV8MulHasShape(input2, 1, 1, 1)) {
#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
    const float32x4_t scale_vec = vdupq_n_f32(input2_data[0]);

    for (int i = 0; i < kElements; i += kMveLanes) {
      const float32x4_t values = vldrwq_f32(input1_data + i);
      const float32x4_t result = vmulq_f32(values, scale_vec);
      vstrwq_f32(output_data + i, result);
    }
#else
    const float scale = input2_data[0];

    for (int i = 0; i < kElements; ++i) {
      output_data[i] = input1_data[i] * scale;
    }
#endif
    return true;
  }

  // Per-timestep broadcast: [1,900,C] * [1,900,1].
  if (HeatstrokeV8MulHasShape(input2, 1, kTimesteps, 1)) {
    for (int t = 0; t < kTimesteps; ++t) {
      const int row_offset = t * channels;

#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
      const float32x4_t scale_vec = vdupq_n_f32(input2_data[t]);

      for (int c = 0; c < channels; c += kMveLanes) {
        const int index = row_offset + c;
        const float32x4_t values = vldrwq_f32(input1_data + index);
        const float32x4_t result = vmulq_f32(values, scale_vec);
        vstrwq_f32(output_data + index, result);
      }
#else
      const float scale = input2_data[t];

      for (int c = 0; c < channels; ++c) {
        const int index = row_offset + c;
        output_data[index] = input1_data[index] * scale;
      }
#endif
    }

    return true;
  }

  return false;
}
// HEATSTROKE_V8_MUL_FASTPATH_END


}  // namespace


TfLiteStatus MulEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<TfLiteMulParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);

  switch (input1->type) {
    case kTfLiteInt8:
    case kTfLiteInt16:
    case kTfLiteInt32:
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
      break;
    case kTfLiteFloat32:
      if (!HeatstrokeV8MulFloatFastPath(params, input1, input2, output)) {
        EvalMulFloatReference(context, node, params, data, input1, input2,
                              output);
      }
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(input1->type), input1->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

TFLMRegistration Register_MUL() {
  return tflite::micro::RegisterOp(MulInit, MulPrepare, MulEval);
}

}  // namespace tflite
