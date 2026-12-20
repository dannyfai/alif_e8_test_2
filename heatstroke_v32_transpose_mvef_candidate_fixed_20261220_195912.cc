/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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
#include "tensorflow/lite/kernels/internal/reference/transpose.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
#include <arm_mve.h>
#endif


namespace tflite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kPermTensor = 1;
constexpr int kOutputTensor = 0;

struct TransposeContext {
  TransposeContext(TfLiteContext* context, TfLiteNode* node) {
    micro_context = GetMicroContext(context);
    input = micro_context->AllocateTempInputTensor(node, kInputTensor);
    perm = micro_context->AllocateTempInputTensor(node, kPermTensor);
    output = micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  }
  ~TransposeContext() {
    micro_context->DeallocateTempTfLiteTensor(input);
    micro_context->DeallocateTempTfLiteTensor(perm);
    micro_context->DeallocateTempTfLiteTensor(output);
  }
  MicroContext* micro_context;
  TfLiteTensor* input;
  TfLiteTensor* perm;
  TfLiteTensor* output;
};

TfLiteStatus TransposePrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  TransposeContext op_context(context, node);

  // Ensure validity of input tensor.
  TF_LITE_ENSURE_MSG(context, NumDimensions(op_context.input) <= 5,
                     "Transpose op only supports 1D-5D input arrays.");
  TF_LITE_ENSURE_TYPES_EQ(context, op_context.input->type,
                          op_context.output->type);

  int dims = NumDimensions(op_context.input);
  const int32_t* perm_data = GetTensorData<int32_t>(op_context.perm);

  // Ensure validity of the permutations tensor as a 1D tensor.
  TF_LITE_ENSURE_EQ(context, NumDimensions(op_context.perm), 1);
  TF_LITE_ENSURE_EQ(context, op_context.perm->dims->data[0], dims);
  for (int idx = 0; idx < dims; ++idx) {
    TF_LITE_ENSURE_MSG(context, (perm_data[idx] >= 0 && perm_data[idx] < dims),
                       "Transpose op permutations array is out of bounds.");
  }

  return kTfLiteOk;
}

// V32 experimental MVE transpose for the model's exact [1,900,128]
// to [1,128,900] permutation [0,2,1].
//
// Each MVE gather loads four consecutive time positions for one channel.
// Gather offsets are byte offsets: 0, 512, 1024, and 1536 bytes.
bool HeatstrokeV32TransposeMveFastPath(
    const TfLiteEvalTensor* input,
    const int32_t* perm_data,
    int perm_count,
    TfLiteEvalTensor* output) {
#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
  constexpr int kTimesteps = 900;
  constexpr int kChannels = 128;

  if (input == nullptr || output == nullptr ||
      perm_data == nullptr ||
      perm_count != 3 ||
      input->type != kTfLiteFloat32 ||
      output->type != kTfLiteFloat32 ||
      input->dims == nullptr ||
      output->dims == nullptr ||
      input->dims->size != 3 ||
      output->dims->size != 3) {
    return false;
  }

  if (input->dims->data[0] != 1 ||
      input->dims->data[1] != kTimesteps ||
      input->dims->data[2] != kChannels ||
      output->dims->data[0] != 1 ||
      output->dims->data[1] != kChannels ||
      output->dims->data[2] != kTimesteps) {
    return false;
  }

  if (perm_data[0] != 0 ||
      perm_data[1] != 2 ||
      perm_data[2] != 1) {
    return false;
  }

  const float* src = tflite::micro::GetTensorData<float>(input);
  float* dst = tflite::micro::GetTensorData<float>(output);
  if (src == nullptr || dst == nullptr) return false;

  constexpr uint32_t kRowBytes = kChannels * sizeof(float);
  const uint32x4_t offsets = {
      0U,
      kRowBytes,
      2U * kRowBytes,
      3U * kRowBytes
  };

  // Both dimensions are divisible by four, so no tail elements remain.
  for (int c = 0; c < kChannels; ++c) {
    float* output_row = dst + c * kTimesteps;

    for (int t = 0; t < kTimesteps; t += 4) {
      const float* base = src + t * kChannels + c;
      const float32x4_t values =
          vldrwq_gather_offset_f32(base, offsets);
      vstrwq_f32(output_row + t, values);
    }
  }

  return true;
#else
  (void)input;
  (void)perm_data;
  (void)perm_count;
  (void)output;
  return false;
#endif
}

TfLiteStatus TransposeEval(TfLiteContext* context, TfLiteNode* node) {


  const TfLiteEvalTensor* perm_tensor =
      tflite::micro::GetEvalInput(context, node, kPermTensor);
  const int32_t* perm_data = perm_tensor->data.i32;
  const int size = perm_tensor->dims->data[0];
  TransposeParams params;
  params.perm_count = size;
  for (int i = 0; i < size; ++i) {
    params.perm[i] = perm_data[i];
  }

  // Transpose kernel only does rearranging values not numeric evaluations
  // on each cell. It's safe to implement per size of scalar type and this
  // trick keeps the total code size in a reasonable range.
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);

  if (HeatstrokeV32TransposeMveFastPath(
          input, perm_data, size, output)) {
    return kTfLiteOk;
  }

  switch (input->type) {
    case kTfLiteFloat32:
      reference_ops::Transpose(params, tflite::micro::GetTensorShape(input),
                               tflite::micro::GetTensorData<float>(input),
                               tflite::micro::GetTensorShape(output),
                               tflite::micro::GetTensorData<float>(output));
      break;
    case kTfLiteInt8:
      reference_ops::Transpose(params, tflite::micro::GetTensorShape(input),
                               tflite::micro::GetTensorData<int8_t>(input),
                               tflite::micro::GetTensorShape(output),
                               tflite::micro::GetTensorData<int8_t>(output));
      break;
    default:
      MicroPrintf(
          "Type %s is currently not supported by Transpose. "
          "Only float32 and int8 is supported",
          TfLiteTypeGetName(input->type));
      return kTfLiteError;
  }

  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_TRANSPOSE() {
  return tflite::micro::RegisterOp(nullptr, TransposePrepare, TransposeEval);
}
}  // namespace tflite
