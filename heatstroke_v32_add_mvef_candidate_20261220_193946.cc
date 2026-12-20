/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/kernels/internal/reference/add.h"

#include <limits>

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"

#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
#include <arm_mve.h>
#endif


namespace tflite {


namespace {

bool HeatstrokeV32AddHasShape(const TfLiteEvalTensor* tensor,
                      int d0, int d1, int d2) {
  return tensor != nullptr &&
         tensor->dims != nullptr &&
         tensor->dims->size == 3 &&
         tensor->dims->data[0] == d0 &&
         tensor->dims->data[1] == d1 &&
         tensor->dims->data[2] == d2;
}

#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
static inline float32x4_t HeatstrokeV32AddClamp(
    float32x4_t value, float amin, float amax) {
  const float32x4_t low = vdupq_n_f32(amin);
  const float32x4_t high = vdupq_n_f32(amax);

  // Preserve scalar comparison behaviour, including NaN propagation.
  value = vpselq_f32(low, value, vcmpltq_f32(value, low));
  value = vpselq_f32(high, value, vcmpgtq_f32(value, high));
  return value;
}
#endif

bool HeatstrokeV32AddFloatMveFastPath(
    const TfLiteAddParams* params,
    const OpDataAdd* data,
    const TfLiteEvalTensor* input1,
    const TfLiteEvalTensor* input2,
    TfLiteEvalTensor* output) {

#if defined(__ARM_FEATURE_MVE) && ((__ARM_FEATURE_MVE & 2) != 0)
  constexpr int kTimesteps = 900;
  constexpr int kLanes = 4;

  if (params == nullptr ||
      params->activation != kTfLiteActNone ||
      input1 == nullptr || input2 == nullptr || output == nullptr ||
      input1->type != kTfLiteFloat32 ||
      input2->type != kTfLiteFloat32 ||
      output->type != kTfLiteFloat32) {
    return false;
  }

  if (data == nullptr) return false;

  if (output->dims == nullptr || output->dims->size != 3 ||
      output->dims->data[0] != 1 ||
      output->dims->data[1] != kTimesteps) {
    return false;
  }

  const int channels = output->dims->data[2];
  if (channels != 32 && channels != 128) return false;
  if ((channels % kLanes) != 0) return false;

  const bool full1 =
      HeatstrokeV32AddHasShape(input1, 1, kTimesteps, channels);
  const bool full2 =
      HeatstrokeV32AddHasShape(input2, 1, kTimesteps, channels);

  const bool scalar1 = HeatstrokeV32AddHasShape(input1, 1, 1, 1);
  const bool scalar2 = HeatstrokeV32AddHasShape(input2, 1, 1, 1);

  const bool time1 =
      HeatstrokeV32AddHasShape(input1, 1, kTimesteps, 1);
  const bool time2 =
      HeatstrokeV32AddHasShape(input2, 1, kTimesteps, 1);

  const bool channel1 =
      HeatstrokeV32AddHasShape(input1, 1, 1, channels);
  const bool channel2 =
      HeatstrokeV32AddHasShape(input2, 1, 1, channels);

  const float* a = tflite::micro::GetTensorData<float>(input1);
  const float* b = tflite::micro::GetTensorData<float>(input2);
  float* dst = tflite::micro::GetTensorData<float>(output);

  if (a == nullptr || b == nullptr || dst == nullptr) return false;

  
  const float amin = data->output_activation_min_f32;
  const float amax = data->output_activation_max_f32;


  const int elements = kTimesteps * channels;

  // Full tensor with full tensor.
  if (full1 && full2) {
    for (int i = 0; i < elements; i += kLanes) {
      const float32x4_t va = vldrwq_f32(a + i);
      const float32x4_t vb = vldrwq_f32(b + i);
      float32x4_t vr = vaddq_f32(va, vb);
      vr = HeatstrokeV32AddClamp(vr, amin, amax);
      vstrwq_f32(dst + i, vr);
    }
    return true;
  }

  // Full tensor with scalar.
  if (full1 && scalar2) {
    const float32x4_t scalar = vdupq_n_f32(b[0]);
    for (int i = 0; i < elements; i += kLanes) {
      const float32x4_t va = vldrwq_f32(a + i);
      float32x4_t vr = vaddq_f32(va, scalar);
      vr = HeatstrokeV32AddClamp(vr, amin, amax);
      vstrwq_f32(dst + i, vr);
    }
    return true;
  }

  // Scalar with full tensor.
  if (scalar1 && full2) {
    const float32x4_t scalar = vdupq_n_f32(a[0]);
    for (int i = 0; i < elements; i += kLanes) {
      const float32x4_t vb = vldrwq_f32(b + i);
      float32x4_t vr = vaddq_f32(scalar, vb);
      vr = HeatstrokeV32AddClamp(vr, amin, amax);
      vstrwq_f32(dst + i, vr);
    }
    return true;
  }

  // Full tensor with one value per timestep.
  if (full1 && time2) {
    for (int t = 0; t < kTimesteps; ++t) {
      const float32x4_t scalar = vdupq_n_f32(b[t]);
      const int row = t * channels;
      for (int c = 0; c < channels; c += kLanes) {
        const float32x4_t va = vldrwq_f32(a + row + c);
        float32x4_t vr = vaddq_f32(va, scalar);
        vr = HeatstrokeV32AddClamp(vr, amin, amax);
        vstrwq_f32(dst + row + c, vr);
      }
    }
    return true;
  }

  // One value per timestep with full tensor.
  if (time1 && full2) {
    for (int t = 0; t < kTimesteps; ++t) {
      const float32x4_t scalar = vdupq_n_f32(a[t]);
      const int row = t * channels;
      for (int c = 0; c < channels; c += kLanes) {
        const float32x4_t vb = vldrwq_f32(b + row + c);
        float32x4_t vr = vaddq_f32(scalar, vb);
        vr = HeatstrokeV32AddClamp(vr, amin, amax);
        vstrwq_f32(dst + row + c, vr);
      }
    }
    return true;
  }

  // Full tensor with one value per channel.
  if (full1 && channel2) {
    for (int t = 0; t < kTimesteps; ++t) {
      const int row = t * channels;
      for (int c = 0; c < channels; c += kLanes) {
        const float32x4_t va = vldrwq_f32(a + row + c);
        const float32x4_t vb = vldrwq_f32(b + c);
        float32x4_t vr = vaddq_f32(va, vb);
        vr = HeatstrokeV32AddClamp(vr, amin, amax);
        vstrwq_f32(dst + row + c, vr);
      }
    }
    return true;
  }

  // One value per channel with full tensor.
  if (channel1 && full2) {
    for (int t = 0; t < kTimesteps; ++t) {
      const int row = t * channels;
      for (int c = 0; c < channels; c += kLanes) {
        const float32x4_t va = vldrwq_f32(a + c);
        const float32x4_t vb = vldrwq_f32(b + row + c);
        float32x4_t vr = vaddq_f32(va, vb);
        vr = HeatstrokeV32AddClamp(vr, amin, amax);
        vstrwq_f32(dst + row + c, vr);
      }
    }
    return true;
  }

  return false;
#else
  (void)params;
  (void)input1;
  (void)input2;
  (void)output;
  (void)data;
  return false;
#endif
}

}  // namespace

TfLiteStatus EvalAdd(TfLiteContext* context, TfLiteNode* node,
                     TfLiteAddParams* params, const OpDataAdd* data,
                     const TfLiteEvalTensor* input1,
                     const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {

  if (HeatstrokeV32AddFloatMveFastPath(
          params, data, input1, input2, output)) {
    return kTfLiteOk;
  }


  // V10_ADD_SHAPE_SPECIALIZED
  // Shape dispatch is outside the contiguous element loops.
  if (data->requires_broadcast &&
      params->activation == kTfLiteActNone &&
      output->type == kTfLiteFloat32 &&
      input1->type == kTfLiteFloat32 &&
      input2->type == kTfLiteFloat32) {

    const auto os = tflite::micro::GetTensorShape(output);
    const auto s1 = tflite::micro::GetTensorShape(input1);
    const auto s2 = tflite::micro::GetTensorShape(input2);

    const bool out_ok = os.DimensionsCount() == 3 &&
        os.Dims(0) == 1 && os.Dims(1) == 900 && os.Dims(2) == 128;
    const bool f1 = s1.DimensionsCount() == 3 &&
        s1.Dims(0) == 1 && s1.Dims(1) == 900 && s1.Dims(2) == 128;
    const bool f2 = s2.DimensionsCount() == 3 &&
        s2.Dims(0) == 1 && s2.Dims(1) == 900 && s2.Dims(2) == 128;
    const bool sc1 = s1.DimensionsCount() == 3 &&
        s1.Dims(0) == 1 && s1.Dims(1) == 1 && s1.Dims(2) == 1;
    const bool sc2 = s2.DimensionsCount() == 3 &&
        s2.Dims(0) == 1 && s2.Dims(1) == 1 && s2.Dims(2) == 1;
    const bool tm1 = s1.DimensionsCount() == 3 &&
        s1.Dims(0) == 1 && s1.Dims(1) == 900 && s1.Dims(2) == 1;
    const bool tm2 = s2.DimensionsCount() == 3 &&
        s2.Dims(0) == 1 && s2.Dims(1) == 900 && s2.Dims(2) == 1;

    if (out_ok) {
      const float* p1 = tflite::micro::GetTensorData<float>(input1);
      const float* p2 = tflite::micro::GetTensorData<float>(input2);
      float* dst = tflite::micro::GetTensorData<float>(output);
      const float amin = data->output_activation_min_f32;
      const float amax = data->output_activation_max_f32;

      // Full + scalar.
      if (f1 && sc2) {
        static bool logged = false;
        if (!logged) { MicroPrintf("V10_ADD_FASTPATH=FULL_PLUS_SCALAR"); logged = true; }
        const float scalar = p2[0];
        for (int i = 0; i < 900 * 128; ++i) {
          float v = p1[i] + scalar;
          if (v < amin) v = amin;
          else if (v > amax) v = amax;
          dst[i] = v;
        }
        return kTfLiteOk;
      }

      // Scalar + full.
      if (sc1 && f2) {
        static bool logged = false;
        if (!logged) { MicroPrintf("V10_ADD_FASTPATH=SCALAR_PLUS_FULL"); logged = true; }
        const float scalar = p1[0];
        for (int i = 0; i < 900 * 128; ++i) {
          float v = scalar + p2[i];
          if (v < amin) v = amin;
          else if (v > amax) v = amax;
          dst[i] = v;
        }
        return kTfLiteOk;
      }

      // Full + temporal.
      if (f1 && tm2) {
        static bool logged = false;
        if (!logged) { MicroPrintf("V10_ADD_FASTPATH=FULL_PLUS_TEMPORAL"); logged = true; }
        for (int t = 0; t < 900; ++t) {
          const float tv = p2[t];
          const float* src = p1 + t * 128;
          float* row = dst + t * 128;
          for (int c = 0; c < 128; ++c) {
            float v = src[c] + tv;
            if (v < amin) v = amin;
            else if (v > amax) v = amax;
            row[c] = v;
          }
        }
        return kTfLiteOk;
      }

      // Temporal + full.
      if (tm1 && f2) {
        static bool logged = false;
        if (!logged) { MicroPrintf("V10_ADD_FASTPATH=TEMPORAL_PLUS_FULL"); logged = true; }
        for (int t = 0; t < 900; ++t) {
          const float tv = p1[t];
          const float* src = p2 + t * 128;
          float* row = dst + t * 128;
          for (int c = 0; c < 128; ++c) {
            float v = tv + src[c];
            if (v < amin) v = amin;
            else if (v > amax) v = amax;
            row[c] = v;
          }
        }
        return kTfLiteOk;
      }
    }
  }

  switch (output->type) {
    case kTfLiteFloat32: {
      tflite::ArithmeticParams op_params = {};
      SetActivationParams(data->output_activation_min_f32,
                          data->output_activation_max_f32, &op_params);
      if (data->requires_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<float>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<float>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<float>(output));
      } else {
        reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                           tflite::micro::GetTensorData<float>(input1),
                           tflite::micro::GetTensorShape(input2),
                           tflite::micro::GetTensorData<float>(input2),
                           tflite::micro::GetTensorShape(output),
                           tflite::micro::GetTensorData<float>(output));
      }
    } break;
    case kTfLiteInt32: {
      tflite::ArithmeticParams op_params = {};
      SetActivationParams(std::numeric_limits<int32_t>::lowest(),
                          std::numeric_limits<int32_t>::max(), &op_params);
      if (data->requires_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int32_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int32_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int32_t>(output));
      } else {
        reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                           tflite::micro::GetTensorData<int32_t>(input1),
                           tflite::micro::GetTensorShape(input2),
                           tflite::micro::GetTensorData<int32_t>(input2),
                           tflite::micro::GetTensorShape(output),
                           tflite::micro::GetTensorData<int32_t>(output));
      }
    } break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(output->type), output->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteStatus EvalAddQuantized(TfLiteContext* context, TfLiteNode* node,
                              TfLiteAddParams* params, const OpDataAdd* data,
                              const TfLiteEvalTensor* input1,
                              const TfLiteEvalTensor* input2,
                              TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params = {};
  op_params.left_shift = data->left_shift;
  op_params.input1_offset = data->input1_offset;
  op_params.input1_multiplier = data->input1_multiplier;
  op_params.input1_shift = data->input1_shift;
  op_params.input2_offset = data->input2_offset;
  op_params.input2_multiplier = data->input2_multiplier;
  op_params.input2_shift = data->input2_shift;
  op_params.output_offset = data->output_offset;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
                      &op_params);
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);

  switch (output->type) {
    case kTfLiteInt8: {
      if (need_broadcast) {
        reference_integer_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int8_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int8_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int8_t>(output));
      } else {
        reference_integer_ops::Add(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int8_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int8_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int8_t>(output));
      }
      break;
    }
    case kTfLiteInt16: {
      if (need_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int16_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int16_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      } else {
        reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                           tflite::micro::GetTensorData<int16_t>(input1),
                           tflite::micro::GetTensorShape(input2),
                           tflite::micro::GetTensorData<int16_t>(input2),
                           tflite::micro::GetTensorShape(output),
                           tflite::micro::GetTensorData<int16_t>(output),
                           false);
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(output->type), output->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

void* AddInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataAdd));
}

TfLiteStatus AddEval(TfLiteContext* context, TfLiteNode* node) {
  auto* params = reinterpret_cast<TfLiteAddParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataAdd* data = static_cast<const OpDataAdd*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kAddInputTensor1);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kAddInputTensor2);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kAddOutputTensor);

  if (output->type == kTfLiteFloat32 || output->type == kTfLiteInt32) {
    TF_LITE_ENSURE_OK(
        context, EvalAdd(context, node, params, data, input1, input2, output));
  } else if (output->type == kTfLiteInt8 || output->type == kTfLiteInt16) {
    TF_LITE_ENSURE_OK(context, EvalAddQuantized(context, node, params, data,
                                                input1, input2, output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(output->type),
                output->type);
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TFLMRegistration Register_ADD() {
  return tflite::micro::RegisterOp(AddInit, AddPrepare, AddEval);
}

}  // namespace tflite
