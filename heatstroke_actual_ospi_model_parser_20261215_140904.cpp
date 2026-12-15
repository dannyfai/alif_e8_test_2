#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "flatbuffers/flatbuffers.h"
#include "tensorflow/lite/schema/schema_generated.h"

static std::string ReadName(const tflite::Tensor* tensor) {
  if (tensor == nullptr || tensor->name() == nullptr) return "(no-name)";
  return tensor->name()->str();
}

static void PrintShape(const tflite::Tensor* tensor) {
  std::cout << "[";
  if (tensor != nullptr && tensor->shape() != nullptr) {
    for (unsigned i = 0; i < tensor->shape()->size(); ++i) {
      if (i) std::cout << ",";
      std::cout << tensor->shape()->Get(i);
    }
  }
  std::cout << "]";
}

static void PrintIndices(const flatbuffers::Vector<int32_t>* values) {
  std::cout << "[";
  if (values != nullptr) {
    for (unsigned i = 0; i < values->size(); ++i) {
      if (i) std::cout << ",";
      std::cout << values->Get(i);
    }
  }
  std::cout << "]";
}

static void PrintIntTensor(const tflite::Model* model,
                           const tflite::Tensor* tensor) {
  if (tensor == nullptr || model->buffers() == nullptr ||
      tensor->buffer() >= model->buffers()->size()) {
    std::cout << "CONSTANT_DATA_UNAVAILABLE\n";
    return;
  }

  const auto* buffer = model->buffers()->Get(tensor->buffer());
  if (buffer == nullptr || buffer->data() == nullptr ||
      buffer->data()->size() == 0) {
    std::cout << "CONSTANT_DATA_EMPTY_OR_NOT_CONSTANT\n";
    return;
  }

  const auto* data = buffer->data();
  const int type = static_cast<int>(tensor->type());
  std::cout << "CONSTANT_DATA_BYTES=" << data->size();

  if (type == static_cast<int>(tflite::TensorType_INT32) &&
      data->size() % sizeof(int32_t) == 0) {
    std::cout << " INT32_VALUES=[";
    for (unsigned i = 0; i < data->size() / sizeof(int32_t); ++i) {
      int32_t value;
      std::memcpy(&value, data->data() + i * sizeof(value), sizeof(value));
      if (i) std::cout << ",";
      std::cout << value;
    }
    std::cout << "]";
  } else if (type == static_cast<int>(tflite::TensorType_INT64) &&
             data->size() % sizeof(int64_t) == 0) {
    std::cout << " INT64_VALUES=[";
    for (unsigned i = 0; i < data->size() / sizeof(int64_t); ++i) {
      int64_t value;
      std::memcpy(&value, data->data() + i * sizeof(value), sizeof(value));
      if (i) std::cout << ",";
      std::cout << value;
    }
    std::cout << "]";
  }

  std::cout << "\n";
}

static bool ParseAt(const std::vector<uint8_t>& bytes,
                    size_t offset,
                    const std::string& label) {
  if (offset >= bytes.size()) return false;

  const uint8_t* data = bytes.data() + offset;
  const size_t size = bytes.size() - offset;

  if (!tflite::ModelBufferHasIdentifier(data)) return false;

  flatbuffers::Verifier verifier(data, size);
  if (!tflite::VerifyModelBuffer(verifier)) {
    std::cout << "TFL3 found at offset " << offset
              << " but FlatBuffer verification failed.\n";
    return false;
  }

  const tflite::Model* model = tflite::GetModel(data);
  if (model == nullptr || model->subgraphs() == nullptr ||
      model->operator_codes() == nullptr || model->buffers() == nullptr) {
    std::cout << "Model tables are incomplete.\n";
    return false;
  }

  std::cout << "\n===== PARSED MODEL: " << label << " =====\n";
  std::cout << "ROOT_OFFSET=" << offset << "\n";
  std::cout << "MODEL_BYTES_FROM_ROOT=" << size << "\n";
  std::cout << "MODEL_VERSION=" << model->version() << "\n";
  std::cout << "SUBGRAPHS=" << model->subgraphs()->size() << "\n";

  for (unsigned sg_index = 0;
       sg_index < model->subgraphs()->size(); ++sg_index) {
    const auto* sg = model->subgraphs()->Get(sg_index);
    if (sg == nullptr || sg->operators() == nullptr ||
        sg->tensors() == nullptr) continue;

    std::cout << "\nSUBGRAPH=" << sg_index
              << " OPERATORS=" << sg->operators()->size()
              << " TENSORS=" << sg->tensors()->size() << "\n";

    for (unsigned op_index = 0;
         op_index < sg->operators()->size(); ++op_index) {
      const auto* op = sg->operators()->Get(op_index);
      if (op == nullptr ||
          op->opcode_index() >= model->operator_codes()->size()) continue;

      const auto* opcode = model->operator_codes()->Get(op->opcode_index());
      const int builtin = static_cast<int>(opcode->builtin_code());

      if (builtin != static_cast<int>(tflite::BuiltinOperator_MEAN) &&
          builtin != static_cast<int>(tflite::BuiltinOperator_MIRROR_PAD)) {
        continue;
      }

      const bool is_mean =
          builtin == static_cast<int>(tflite::BuiltinOperator_MEAN);

      std::cout << "\n--- OPERATOR " << op_index
                << " NAME=" << (is_mean ? "MEAN" : "MIRROR_PAD")
                << " BUILTIN_CODE=" << builtin << " ---\n";

      std::cout << "INPUT_INDICES=";
      PrintIndices(op->inputs());
      std::cout << " OUTPUT_INDICES=";
      PrintIndices(op->outputs());
      std::cout << "\n";

      if (op->inputs() != nullptr) {
        for (unsigned j = 0; j < op->inputs()->size(); ++j) {
          const int32_t tensor_index = op->inputs()->Get(j);
          if (tensor_index < 0 ||
              static_cast<unsigned>(tensor_index) >= sg->tensors()->size()) {
            continue;
          }

          const auto* tensor = sg->tensors()->Get(tensor_index);
          std::cout << "INPUT_" << j
                    << " TENSOR=" << tensor_index
                    << " NAME=" << ReadName(tensor)
                    << " TYPE=" << static_cast<int>(tensor->type())
                    << " SHAPE=";
          PrintShape(tensor);
          std::cout << " BUFFER=" << tensor->buffer() << "\n";

          if ((is_mean && j == 1) || (!is_mean && j == 1)) {
            PrintIntTensor(model, tensor);
          }
        }
      }

      if (op->outputs() != nullptr) {
        for (unsigned j = 0; j < op->outputs()->size(); ++j) {
          const int32_t tensor_index = op->outputs()->Get(j);
          if (tensor_index < 0 ||
              static_cast<unsigned>(tensor_index) >= sg->tensors()->size()) {
            continue;
          }

          const auto* tensor = sg->tensors()->Get(tensor_index);
          std::cout << "OUTPUT_" << j
                    << " TENSOR=" << tensor_index
                    << " NAME=" << ReadName(tensor)
                    << " TYPE=" << static_cast<int>(tensor->type())
                    << " SHAPE=";
          PrintShape(tensor);
          std::cout << "\n";
        }
      }

      if (is_mean &&
          op->builtin_options_type() == tflite::BuiltinOptions_MeanOptions) {
        const auto* options = op->builtin_options_as_MeanOptions();
        if (options != nullptr) {
          std::cout << "MEAN_KEEP_DIMS="
                    << (options->keep_dims() ? 1 : 0) << "\n";
        }
      }

      if (!is_mean &&
          op->builtin_options_type() ==
              tflite::BuiltinOptions_MirrorPadOptions) {
        const auto* options = op->builtin_options_as_MirrorPadOptions();
        if (options != nullptr) {
          std::cout << "MIRROR_MODE="
                    << static_cast<int>(options->mode())
                    << " (0=REFLECT, 1=SYMMETRIC)\n";
        }
      }
    }
  }

  std::cout << "\nMODEL_PARSE_RESULT=PASS\n";
  return true;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: parser model_or_ospi.bin\n";
    return 2;
  }

  std::ifstream file(argv[1], std::ios::binary);
  if (!file) {
    std::cerr << "Cannot open " << argv[1] << "\n";
    return 2;
  }

  std::vector<uint8_t> bytes(
      (std::istreambuf_iterator<char>(file)),
      std::istreambuf_iterator<char>());

  std::cout << "\nFILE=" << argv[1]
            << "\nFILE_BYTES=" << bytes.size() << "\n";

  bool found = false;
  for (size_t pos = 4; pos <= bytes.size(); ++pos) {
    if (pos + 0 > bytes.size()) break;
    if (pos >= 4 &&
        std::memcmp(bytes.data() + pos - 4, "TFL3", 4) == 0) {
      const size_t root_offset = pos - 4;
      if (ParseAt(bytes, root_offset, argv[1])) {
        found = true;
        break;
      }
    }
  }

  if (!found) {
    std::cerr << "ERROR: No valid TFLite FlatBuffer with TFL3 identifier found.\n";
    return 1;
  }

  return 0;
}
