/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include <cfloat>
#include <cstdint>
#include <type_traits>
#include <stdint.h>
#include <zephyr/kernel.h>


// TCN_DIV_RECIPROCAL_DIAGNOSTIC_V2
namespace tcn_div_diag_v2 {
volatile uint32_t total_eval_calls = 0U;
volatile uint32_t float_eval_calls = 0U;
volatile uint32_t int32_eval_calls = 0U;
volatile uint32_t int8_eval_calls = 0U;
volatile uint32_t scalar_shape_hits = 0U;
volatile uint32_t finite_denominator_hits = 0U;
volatile uint32_t finite_reciprocal_hits = 0U;
volatile uint32_t fast_path_hits = 0U;
volatile uint32_t reference_fallback_hits = 0U;
volatile uint32_t float_reference_fallback_hits = 0U;
}  // namespace tcn_div_diag_v2


#include "tensorflow/lite/kernels/internal/reference/div.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"


// TCN_DIV_RECIPROCAL_DIAGNOSTIC_V3
// Record shape eligibility, fallback reason, DIV cycles and graph operator cycles.
namespace {
constexpr unsigned int kTcnDivTraceV3Capacity = 32;
constexpr unsigned int kTcnDivTraceV3Words = 32;

unsigned int tcn_div_trace_v3[kTcnDivTraceV3Capacity]
                              [kTcnDivTraceV3Words] = {};
unsigned int tcn_div_trace_v3_total = 0;
unsigned int tcn_div_trace_v3_consumed = 0;
unsigned int tcn_div_operator_trace_start_v3 = 0;
int tcn_div_current_operator_v3 = -1;
}

extern "C" unsigned int TcnDivDiagBeginOperatorV3(int operator_index) {
  tcn_div_current_operator_v3 = operator_index;
  tcn_div_operator_trace_start_v3 = tcn_div_trace_v3_total;
  return k_cycle_get_32();
}

extern "C" void TcnDivDiagEndOperatorV3(
    int operator_index, unsigned int start_cycles) {
  const unsigned int elapsed = k_cycle_get_32() - start_cycles;
  const unsigned int trace_end = tcn_div_trace_v3_total;
  const unsigned int oldest =
      trace_end > kTcnDivTraceV3Capacity
          ? trace_end - kTcnDivTraceV3Capacity
          : 0;

  const unsigned int first =
      tcn_div_operator_trace_start_v3 < oldest
          ? oldest
          : tcn_div_operator_trace_start_v3;

  // Update only trace records emitted by this graph operator invocation.
  // Earlier samples with the same operator index remain untouched.
  for (unsigned int seq = first; seq < trace_end; ++seq) {
    unsigned int* record =
        tcn_div_trace_v3[seq % kTcnDivTraceV3Capacity];

    if (record[0] == seq &&
        static_cast<int>(record[1]) == operator_index) {
      record[30] = elapsed;
    }
  }

  tcn_div_current_operator_v3 = -1;
}

extern "C" void TcnDivDiagRecordV3(
    int type,
    int input1_tensor, int input2_tensor, int output_tensor,
    int rank1, int flat1, const int* dims1,
    int rank2, int flat2, const int* dims2,
    int rank_out, int flat_out, const int* dims_out,
    int reason, int requires_broadcast,
    unsigned int div_cycles) {
  const unsigned int seq = tcn_div_trace_v3_total++;
  unsigned int* r = tcn_div_trace_v3[seq % kTcnDivTraceV3Capacity];

  for (unsigned int i = 0; i < kTcnDivTraceV3Words; ++i) {
    r[i] = 0;
  }

  r[0] = seq;
  r[1] = static_cast<unsigned int>(tcn_div_current_operator_v3);
  r[2] = static_cast<unsigned int>(type);
  r[3] = static_cast<unsigned int>(input1_tensor);
  r[4] = static_cast<unsigned int>(input2_tensor);
  r[5] = static_cast<unsigned int>(output_tensor);

  r[6] = static_cast<unsigned int>(rank1);
  r[7] = static_cast<unsigned int>(flat1);
  for (int i = 0; i < rank1 && i < 5; ++i) {
    r[8 + i] = static_cast<unsigned int>(dims1[i]);
  }

  r[13] = static_cast<unsigned int>(rank2);
  r[14] = static_cast<unsigned int>(flat2);
  for (int i = 0; i < rank2 && i < 5; ++i) {
    r[15 + i] = static_cast<unsigned int>(dims2[i]);
  }

  r[20] = static_cast<unsigned int>(rank_out);
  r[21] = static_cast<unsigned int>(flat_out);
  for (int i = 0; i < rank_out && i < 5; ++i) {
    r[22 + i] = static_cast<unsigned int>(dims_out[i]);
  }

  r[27] = static_cast<unsigned int>(reason);
  r[28] = static_cast<unsigned int>(requires_broadcast);
  r[29] = div_cycles;
  r[30] = 0;  // Filled by the graph dispatcher after the operator returns.
}

extern "C" unsigned int TcnDivDiagGetTraceV3(
    unsigned int* out, unsigned int max_records) {
  if (out == nullptr || max_records == 0) {
    return 0;
  }

  unsigned int available = tcn_div_trace_v3_total - tcn_div_trace_v3_consumed;
  if (available > max_records) {
    available = max_records;
  }

  for (unsigned int i = 0; i < available; ++i) {
    const unsigned int seq = tcn_div_trace_v3_consumed + i;
    const unsigned int* r =
        tcn_div_trace_v3[seq % kTcnDivTraceV3Capacity];

    for (unsigned int j = 0; j < kTcnDivTraceV3Words; ++j) {
      out[i * kTcnDivTraceV3Words + j] = r[j];
    }
  }

  tcn_div_trace_v3_consumed += available;
  return available;
}


namespace tflite {
namespace {

constexpr int kInputTensor1 = 0;
constexpr int kInputTensor2 = 1;
constexpr int kOutputTensor = 0;

struct OpDataDiv {
  // Parameters used in the quantized paths where the output is 8bit
  int32_t input1_zero_point;
  int32_t input2_zero_point;
  int32_t output_zero_point;
  int32_t output_activation_min;
  int32_t output_activation_max;

  // Parameters used in all quantized paths
  int32_t output_multiplier;
  int output_shift;
};

TfLiteStatus CalculateOpDataDiv(TfLiteContext* context, TfLiteTensor* input1,
                                TfLiteTensor* input2, TfLiteTensor* output,
                                TfLiteDivParams* params, OpDataDiv* data) {
  TF_LITE_ENSURE_TYPES_EQ(context, input1->type, input2->type);
  TF_LITE_ENSURE_TYPES_EQ(context, input1->type, output->type);

  if (output->type == kTfLiteInt8) {
    TF_LITE_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));
    const double real_multiplier = static_cast<double>(
        input1->params.scale / (input2->params.scale * output->params.scale));
    QuantizeMultiplier(real_multiplier, &data->output_multiplier,
                       &data->output_shift);
    data->input1_zero_point = input1->params.zero_point;
    data->input2_zero_point = input2->params.zero_point;
    data->output_zero_point = output->params.zero_point;
  }

  return kTfLiteOk;
}

void* DivInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataDiv));
}

TfLiteStatus DivPrepare(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  TFLITE_DCHECK(node->builtin_data != nullptr);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kInputTensor1);
  TF_LITE_ENSURE(context, input1 != nullptr);
  TfLiteTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kInputTensor2);
  TF_LITE_ENSURE(context, input2 != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  OpDataDiv* data = static_cast<OpDataDiv*>(node->user_data);
  auto* params = reinterpret_cast<TfLiteDivParams*>(node->builtin_data);

  TF_LITE_ENSURE_STATUS(
      CalculateOpDataDiv(context, input1, input2, output, params, data));

  if (output->type == kTfLiteInt32) {
    // Only support int32 unquantized DIV for now.
    TF_LITE_ENSURE_EQ(context, input1->quantization.type,
                      kTfLiteNoQuantization);
    TF_LITE_ENSURE_EQ(context, input2->quantization.type,
                      kTfLiteNoQuantization);
  }

  micro_context->DeallocateTempTfLiteTensor(input1);
  micro_context->DeallocateTempTfLiteTensor(input2);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

template <typename T>
void EvalDiv(TfLiteContext* context, TfLiteNode* node, TfLiteDivParams* params,
             const OpDataDiv* data, const TfLiteEvalTensor* input1,
             const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  if constexpr (std::is_same<T, float>::value) {
    ++tcn_div_diag_v2::float_eval_calls;
  } else {
    ++tcn_div_diag_v2::int32_eval_calls;
  }
  tflite::ArithmeticParams op_params = {};

  const auto v3_input1_shape = tflite::micro::GetTensorShape(input1);
  const auto v3_input2_shape = tflite::micro::GetTensorShape(input2);
  const auto v3_output_shape = tflite::micro::GetTensorShape(output);
  const unsigned int v3_div_start_cycles = k_cycle_get_32();

  // Reason: 1=scalar-denominator fast path, 2=shape-ineligible,
  // 3=invalid denominator, 4=invalid reciprocal, 5=int32 reference path,
  // 6=channel-wise denominator broadcast reciprocal fast path.
  int v3_reason = std::is_same<T, float>::value ? 2 : 5;

  auto v3_record = [&](int reason, int requires_broadcast) {
    int v3_dims1[5] = {};
    int v3_dims2[5] = {};
    int v3_dims_out[5] = {};

    const int v3_rank1 = v3_input1_shape.DimensionsCount();
    const int v3_rank2 = v3_input2_shape.DimensionsCount();
    const int v3_rank_out = v3_output_shape.DimensionsCount();

    for (int i = 0; i < v3_rank1 && i < 5; ++i) {
      v3_dims1[i] = v3_input1_shape.Dims(i);
    }
    for (int i = 0; i < v3_rank2 && i < 5; ++i) {
      v3_dims2[i] = v3_input2_shape.Dims(i);
    }
    for (int i = 0; i < v3_rank_out && i < 5; ++i) {
      v3_dims_out[i] = v3_output_shape.Dims(i);
    }

    const int v3_input1_tensor =
        node->inputs != nullptr && node->inputs->size > 0
            ? node->inputs->data[0] : -1;
    const int v3_input2_tensor =
        node->inputs != nullptr && node->inputs->size > 1
            ? node->inputs->data[1] : -1;
    const int v3_output_tensor =
        node->outputs != nullptr && node->outputs->size > 0
            ? node->outputs->data[0] : -1;

    TcnDivDiagRecordV3(
        std::is_same<T, float>::value ? 1 : 2,
        v3_input1_tensor, v3_input2_tensor, v3_output_tensor,
        v3_rank1, v3_input1_shape.FlatSize(), v3_dims1,
        v3_rank2, v3_input2_shape.FlatSize(), v3_dims2,
        v3_rank_out, v3_output_shape.FlatSize(), v3_dims_out,
        reason, requires_broadcast,
        k_cycle_get_32() - v3_div_start_cycles);
  };


#define TF_LITE_DIV(type, opname, data_type)                           \
  data_type output_activation_min, output_activation_max;              \
  CalculateActivationRange(params->activation, &output_activation_min, \
                           &output_activation_max);                    \
  SetActivationParams(output_activation_min, output_activation_max,    \
                      &op_params);                                     \
  type::opname(op_params, tflite::micro::GetTensorShape(input1),       \
               tflite::micro::GetTensorData<data_type>(input1),        \
               tflite::micro::GetTensorShape(input2),                  \
               tflite::micro::GetTensorData<data_type>(input2),        \
               tflite::micro::GetTensorShape(output),                  \
               tflite::micro::GetTensorData<data_type>(output))

  // TCN_DIV_CHANNELWISE_DENOM_RECIPROCAL_FASTPATH_V1
  // Specialize the measured [1,900,C] / [1,1,C] float32 broadcast shapes.
  // Validate every denominator and reciprocal before writing any output.
  if constexpr (std::is_same<T, float>::value) {
    const auto channel_input1_shape =
        tflite::micro::GetTensorShape(input1);
    const auto channel_input2_shape =
        tflite::micro::GetTensorShape(input2);
    const auto channel_output_shape =
        tflite::micro::GetTensorShape(output);

    const int channel_rank1 = channel_input1_shape.DimensionsCount();
    const int channel_rank2 = channel_input2_shape.DimensionsCount();
    const int channel_rank_out = channel_output_shape.DimensionsCount();

    if (channel_rank1 == 3 && channel_rank2 == 3 &&
        channel_rank_out == 3 &&
        channel_input1_shape.Dims(0) == 1 &&
        channel_input1_shape.Dims(1) == 900 &&
        (channel_input1_shape.Dims(2) == 32 ||
         channel_input1_shape.Dims(2) == 128) &&
        channel_input2_shape.Dims(0) == 1 &&
        channel_input2_shape.Dims(1) == 1 &&
        channel_input2_shape.Dims(2) == channel_input1_shape.Dims(2) &&
        channel_output_shape.Dims(0) == channel_input1_shape.Dims(0) &&
        channel_output_shape.Dims(1) == channel_input1_shape.Dims(1) &&
        channel_output_shape.Dims(2) == channel_input1_shape.Dims(2)) {
      const int channel_rows = channel_input1_shape.Dims(1);
      const int channel_count = channel_input1_shape.Dims(2);

      float channel_reciprocals[128] = {};

      const float* channel_denominators =
          tflite::micro::GetTensorData<float>(input2);

      bool channel_reciprocals_valid = true;

      v3_reason = 3;

      for (int channel = 0; channel < channel_count; ++channel) {
        const float denominator = channel_denominators[channel];

        if (!(denominator > -FLT_MAX && denominator < FLT_MAX) ||
            denominator == 0.0f) {
          channel_reciprocals_valid = false;
          break;
        }

        const float reciprocal = 1.0f / denominator;
        v3_reason = 4;

        if (!(reciprocal > -FLT_MAX && reciprocal < FLT_MAX) ||
            reciprocal == 0.0f) {
          channel_reciprocals_valid = false;
          break;
        }

        channel_reciprocals[channel] = reciprocal;
      }

      if (channel_reciprocals_valid) {
        float output_activation_min;
        float output_activation_max;

        CalculateActivationRange(params->activation,
                                 &output_activation_min,
                                 &output_activation_max);

        const float* channel_input_data =
            tflite::micro::GetTensorData<float>(input1);

        float* channel_output_data =
            tflite::micro::GetTensorData<float>(output);

        for (int row = 0; row < channel_rows; ++row) {
          const int row_offset = row * channel_count;

          for (int channel = 0; channel < channel_count; ++channel) {
            const int index = row_offset + channel;

            channel_output_data[index] = ActivationFunctionWithMinMax(
                channel_input_data[index] * channel_reciprocals[channel],
                output_activation_min,
                output_activation_max);
          }
        }

        ++tcn_div_diag_v2::fast_path_hits;

        v3_record(6, 1);
        return;
      }
    }
  }

  // TCN_DIV_SCALAR_DENOM_RECIPROCAL_FASTPATH_V1
  // Specialize float32 DIV when input2 is a single finite nonzero value.
  // All other types and shapes retain the original reference implementation.
  if constexpr (std::is_same<T, float>::value) {
    const auto input1_shape = tflite::micro::GetTensorShape(input1);
    const auto input2_shape = tflite::micro::GetTensorShape(input2);
    const auto output_shape = tflite::micro::GetTensorShape(output);

    if (input2_shape.FlatSize() == 1 &&
        input1_shape.FlatSize() == output_shape.FlatSize()) {
      v3_reason = 3;
      ++tcn_div_diag_v2::scalar_shape_hits;
      const float denominator =
          tflite::micro::GetTensorData<float>(input2)[0];

      // Reject zero, NaN, and infinity. Fall back to the reference path.
      if (denominator > -FLT_MAX && denominator < FLT_MAX &&
          denominator != 0.0f) {
        v3_reason = 4;
        ++tcn_div_diag_v2::finite_denominator_hits;
        const float reciprocal = 1.0f / denominator;

        // Reject reciprocal overflow, underflow-to-zero, NaN, and infinity.
        if (reciprocal > -FLT_MAX && reciprocal < FLT_MAX &&
            reciprocal != 0.0f) {
          v3_reason = 1;
          ++tcn_div_diag_v2::finite_reciprocal_hits;
          ++tcn_div_diag_v2::fast_path_hits;
          float output_activation_min;
          float output_activation_max;
          CalculateActivationRange(params->activation,
                                   &output_activation_min,
                                   &output_activation_max);

          const float* input1_data =
              tflite::micro::GetTensorData<float>(input1);
          float* output_data =
              tflite::micro::GetTensorData<float>(output);

          const int flat_size = output_shape.FlatSize();

          for (int i = 0; i < flat_size; ++i) {
            output_data[i] = ActivationFunctionWithMinMax(
                input1_data[i] * reciprocal,
                output_activation_min,
                output_activation_max);
          }
          v3_record(1, 0);
          return;
        }
      }
    }
  }

  ++tcn_div_diag_v2::reference_fallback_hits;
  if constexpr (std::is_same<T, float>::value) {
    ++tcn_div_diag_v2::float_reference_fallback_hits;
  }

  bool requires_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);

  if (requires_broadcast) {
    TF_LITE_DIV(reference_ops, BroadcastDivSlow, T);
  } else {
    TF_LITE_DIV(reference_ops, Div, T);
  }
  v3_record(v3_reason, requires_broadcast ? 1 : 0);
#undef TF_LITE_DIV
}

TfLiteStatus EvalQuantized(TfLiteContext* context, TfLiteNode* node,
                           TfLiteDivParams* params, const OpDataDiv* data,
                           const TfLiteEvalTensor* input1,
                           const TfLiteEvalTensor* input2,
                           TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params = {};

#define TF_LITE_DIV(type, opname, dtype)                         \
  type::opname(op_params, tflite::micro::GetTensorShape(input1), \
               tflite::micro::GetTensorData<dtype>(input1),      \
               tflite::micro::GetTensorShape(input2),            \
               tflite::micro::GetTensorData<dtype>(input2),      \
               tflite::micro::GetTensorShape(output),            \
               tflite::micro::GetTensorData<dtype>(output))

  if (input1->type == kTfLiteInt8 && input2->type == kTfLiteInt8 &&
      output->type == kTfLiteInt8) {
    SetActivationParams(data->output_activation_min,
                        data->output_activation_max, &op_params);
    op_params.input1_offset = -data->input1_zero_point;
    op_params.input2_offset = -data->input2_zero_point;
    op_params.output_offset = data->output_zero_point;
    op_params.output_multiplier = data->output_multiplier;
    op_params.output_shift = data->output_shift;

    bool requires_broadcast = reference_ops::ProcessBroadcastShapes(
        tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorShape(input2), &op_params);

    if (requires_broadcast) {
      TF_LITE_DIV(reference_ops, BroadcastDivSlow, int8_t);
    } else {
      TF_LITE_DIV(reference_ops, Div, int8_t);
    }
#undef TF_LITE_DIV
  } else {
    MicroPrintf("Unsupported combination of input and output types in DIV.");
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteStatus DivEval(TfLiteContext* context, TfLiteNode* node) {
  ++tcn_div_diag_v2::total_eval_calls;
  TFLITE_DCHECK(node->builtin_data != nullptr);
  auto* params = static_cast<TfLiteDivParams*>(node->builtin_data);
  TFLITE_DCHECK(node->user_data != nullptr);
  auto* data = static_cast<OpDataDiv*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kInputTensor1);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kInputTensor2);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);

  if (output->type == kTfLiteFloat32) {
    EvalDiv<float>(context, node, params, data, input1, input2, output);
  } else if (output->type == kTfLiteInt32) {
    EvalDiv<int32_t>(context, node, params, data, input1, input2, output);
  } else if (output->type == kTfLiteInt8) {
    ++tcn_div_diag_v2::int8_eval_calls;
    TF_LITE_ENSURE_OK(context, EvalQuantized(context, node, params, data,
                                             input1, input2, output));
  } else {
    MicroPrintf(
        "DIV only supports FLOAT32, INT32, quantized INT8 "
        "now, got type %s (%d).",
        TfLiteTypeGetName(output->type), output->type);
    return kTfLiteError;
  }

  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_DIV() {
  return tflite::micro::RegisterOp(DivInit, DivPrepare, DivEval);
}

}  // namespace tflite

// Diagnostic snapshot API. Counter deltas are printed by MainLoop only
// after each inference; no UART output occurs inside the DIV kernel.
extern "C" void TcnDivReciprocalGetStatsV2(uint32_t* out) {
  if (out == nullptr) {
    return;
  }
  out[0] = tcn_div_diag_v2::total_eval_calls;
  out[1] = tcn_div_diag_v2::float_eval_calls;
  out[2] = tcn_div_diag_v2::int32_eval_calls;
  out[3] = tcn_div_diag_v2::int8_eval_calls;
  out[4] = tcn_div_diag_v2::scalar_shape_hits;
  out[5] = tcn_div_diag_v2::finite_denominator_hits;
  out[6] = tcn_div_diag_v2::finite_reciprocal_hits;
  out[7] = tcn_div_diag_v2::fast_path_hits;
  out[8] = tcn_div_diag_v2::reference_fallback_hits;
  out[9] = tcn_div_diag_v2::float_reference_fallback_hits;
}
