#ifdef BENCH_ONNX_LIGHT
#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/shapes/shape_inference.h"
#include "onnx_extensions/patterns/dispatch_table.h"
#include "onnx_extensions/shapes/dispatch_table.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/stream.h"
#else
#include "onnx/common/file_utils.h"
#include "onnx/onnx_pb.h"
#include "onnx/shape_inference/implementation.h"
#endif

#include <cerrno>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;
#ifdef BENCH_ONNX_LIGHT
namespace ox = ONNX_LIGHT_NAMESPACE;
#else
namespace ox = ONNX_NAMESPACE;
#endif

using ox::ModelProto;
using ox::TensorProto;
using ox::ValueInfoProto;

constexpr int kBranches = 32;
constexpr int kWidth = 128;
constexpr int kRelus = 4;
constexpr int kOpset = 18;
constexpr int kIR = 10;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <typename Int = int>
Int integer(std::string_view text, Int min, Int max) {
  Int value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  require(error == std::errc{} && end == text.data() + text.size() &&
              value >= min && value <= max,
          "Invalid benchmark integer");
  return value;
}

fs::path weights_path(const fs::path &model) {
  return model.string() + ".data";
}

void sync_file(const fs::path &path) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0)
    throw std::system_error(errno, std::generic_category(), path.string());
  const int result = fsync(fd);
  const int error = errno;
  const int closed = close(fd);
  if (result != 0 || closed != 0)
    throw std::system_error(result != 0 ? error : errno,
                            std::generic_category(), path.string());
}

void value_info(ValueInfoProto &value, const std::string &name, int first,
                int second) {
  value.set_name(name);
  auto *tensor = value.mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  auto *shape = tensor->mutable_shape();
  shape->add_dim()->set_dim_value(first);
  shape->add_dim()->set_dim_value(second);
}

template <typename Message> void write_property(Message &message) {
  message.clear_metadata_props();
  auto *entry = message.add_metadata_props();
  entry->set_key("benchmark");
  entry->set_value("model-metadata");
}

void write_metadata(ModelProto &model) {
  write_property(model);
  for (auto &node : *model.mutable_graph()->mutable_node())
    write_property(node);
}

size_t read_metadata(const ModelProto &model) {
  size_t touched = 0;
  const auto traverse = [&](const auto &message) {
    for (const auto &entry : message.metadata_props())
      touched += entry.key().size() + entry.value().size();
  };
  traverse(model);
  for (const auto &node : model.graph().node()) {
    touched += node.op_type().size();
    for (const auto &name : node.input())
      touched += name.size();
    for (const auto &name : node.output())
      touched += name.size();
    traverse(node);
  }
  for (const auto &weight : model.graph().initializer()) {
    touched += weight.name().size() + weight.data_type();
    for (int64_t dim : weight.dims())
      touched += static_cast<size_t>(dim);
  }
  return touched;
}

#ifdef BENCH_ONNX_LIGHT
auto schema_lookup() {
  return [](const std::string &op) {
    return ox::onnx_op::GetAllOnnxOpSchemasWithHistory(op, false);
  };
}
#endif

ModelProto build_model(const std::vector<std::string> &payload, int width) {
  const std::string input = "X";
#ifdef BENCH_ONNX_LIGHT
  ox::core::builder::GraphBuilder builder("sweep", schema_lookup(),
                                          {{"", kOpset}});
  ValueInfoProto input_info;
  value_info(input_info, input, 1, kWidth);
  builder.MakeInput(input_info);
  auto add_node = [&](const std::string &op,
                      const std::vector<std::string> &inputs,
                      const std::string &output) {
    builder.MakeNode(op, inputs, {output});
  };
#else
  ModelProto model;
  model.set_ir_version(kIR);
  model.add_opset_import()->set_version(kOpset);
  auto &graph = *model.mutable_graph();
  graph.set_name("sweep");
  value_info(*graph.add_input(), input, 1, kWidth);
  auto add_node = [&](const std::string &op,
                      const std::vector<std::string> &inputs,
                      const std::string &output) {
    auto *node = graph.add_node();
    node->set_op_type(op);
    for (const auto &name : inputs)
      node->add_input(name);
    node->add_output(output);
  };
#endif
  for (int branch = 0; branch < kBranches; ++branch) {
    const std::string suffix = std::to_string(branch);
    const std::string name = "W" + suffix;
    TensorProto weight;
    weight.set_name(name);
    weight.set_data_type(TensorProto::FLOAT);
    weight.add_dims(kWidth);
    weight.add_dims(width);
    weight.set_raw_data(payload[branch]);
#ifdef BENCH_ONNX_LIGHT
    builder.MakeInitializerMove(std::move(weight));
#else
    *graph.add_initializer() = std::move(weight);
#endif
    std::string previous = "matmul_" + suffix;
    add_node("MatMul", {input, name}, previous);
    for (int index = 0; index < kRelus; ++index) {
      std::string next = "relu_" + suffix + "_" + std::to_string(index);
      add_node(index == 0 ? "Identity" : "Relu", {previous}, next);
      previous = std::move(next);
    }
#ifdef BENCH_ONNX_LIGHT
    ValueInfoProto output;
    value_info(output, previous, 1, width);
    builder.MakeOutput(output);
#else
    value_info(*graph.add_output(), previous, 1, width);
#endif
  }
#ifdef BENCH_ONNX_LIGHT
  auto model = builder.ToModel(kIR);
#endif
  write_metadata(model);
  return model;
}

std::string_view raw_view(const TensorProto &tensor) {
#ifdef BENCH_ONNX_LIGHT
  const auto &raw = tensor.ref_raw_data();
  return {reinterpret_cast<const char *>(raw.data()), raw.size()};
#else
  return tensor.raw_data();
#endif
}

void validate_model(const ModelProto &model, int width,
                    bool optimized = false) {
  const auto &graph = model.graph();
  require(graph.output_size() == kBranches &&
              graph.initializer_size() == kBranches &&
              (optimized ? graph.node_size() > 0
                         : graph.node_size() == kBranches * (kRelus + 1)),
          "Unexpected benchmark graph");
  for (const auto &tensor : graph.initializer()) {
    const auto raw = raw_view(tensor);
    const std::string_view name(tensor.name());
    require(name.starts_with("W") && tensor.dims_size() == 2 &&
                tensor.dims(0) == kWidth && tensor.dims(1) == width &&
                raw.size() == static_cast<size_t>(kWidth) * width * 4,
            "Missing tensor payload");
    const int value = integer(name.substr(1), 0, kBranches - 1) + 1;
    require(raw.front() == value && raw[raw.size() / 2] == value &&
                raw.back() == value,
            "Incorrect tensor payload");
  }
}

#ifndef BENCH_ONNX_LIGHT
void add_external_entry(TensorProto &tensor, const std::string &key,
                        const std::string &value) {
  auto *entry = tensor.add_external_data();
  entry->set_key(key);
  entry->set_value(value);
}

// ONNX has no ModelProto-level C++ external-weight API. This adapter handles
// only the benchmark's dense, contiguous sidecar; raw bytes are read/written
// directly.
void read_external(ModelProto &model, const fs::path &sidecar) {
  std::ifstream in(sidecar, std::ios::binary);
  in.exceptions(std::ios::badbit | std::ios::failbit);
  const auto file_size = fs::file_size(sidecar);
  for (auto &tensor : *model.mutable_graph()->mutable_initializer()) {
    size_t offset = 0, length = 0;
    bool location = false;
    for (const auto &entry : tensor.external_data()) {
      if (entry.key() == "offset")
        offset = integer<size_t>(entry.value(), 0, file_size);
      else if (entry.key() == "length")
        length = integer<size_t>(entry.value(), 1, file_size);
      else if (entry.key() == "location")
        location = entry.value() == sidecar.filename().string();
    }
    require(location && length && offset <= file_size &&
                length <= file_size - offset &&
                tensor.data_location() == TensorProto::EXTERNAL &&
                !tensor.has_raw_data(),
            "Invalid benchmark external data");
    auto &data = *tensor.mutable_raw_data();
    data.resize(length);
    in.seekg(offset);
    in.read(data.data(), data.size());
    tensor.clear_external_data();
    tensor.clear_data_location();
  }
}

std::vector<std::string> write_external(ModelProto &model,
                                        const fs::path &sidecar) {
  std::ofstream out(sidecar, std::ios::binary | std::ios::trunc);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  size_t offset = 0;
  std::vector<std::string> payload;
  payload.reserve(model.graph().initializer_size());
  for (auto &tensor : *model.mutable_graph()->mutable_initializer()) {
    // Keep ownership outside the timed interval when the caller can release it.
    payload.emplace_back(std::move(*tensor.mutable_raw_data()));
    tensor.clear_raw_data();
    const auto &data = payload.back();
    add_external_entry(tensor, "location", sidecar.filename().string());
    add_external_entry(tensor, "offset", std::to_string(offset));
    add_external_entry(tensor, "length", std::to_string(data.size()));
    tensor.set_data_location(TensorProto::EXTERNAL);
    out.write(data.data(), data.size());
    offset += data.size();
  }
  out.close();
  return payload;
}
#endif

ModelProto load_model(const fs::path &path, int threads, bool external) {
  ModelProto model;
#ifdef BENCH_ONNX_LIGHT
  ox::ParseOptions options;
  options.num_threads = threads;
  options.no_copy = false;
  if (external) {
    ox::utils::TwoFilesStream stream(path.string(),
                                     weights_path(path).string());
    ox::ParseModelProtoFromStream(model, stream, options);
  } else {
    ox::utils::MmapFileStream stream(path.string());
    ox::ParseModelProtoFromStream(model, stream, options);
  }
#else
  require(threads == 1, "ONNX only supports sequential I/O in this benchmark");
  ox::LoadProtoFromPath(path.string(), model);
  if (external)
    read_external(model, weights_path(path));
#endif
  return model;
}

std::vector<std::string> save_model(ModelProto &model, const fs::path &path,
                                    int threads, bool external) {
  std::vector<std::string> retained_payload;
#ifdef BENCH_ONNX_LIGHT
  ox::SerializeOptions options;
  options.num_threads = threads;
  options.raw_data_threshold = 0;
  if (external) {
    ox::utils::TwoFilesWriteStream stream(path.string(),
                                          weights_path(path).string());
    require(ox::SerializeModelProtoToStream(model, stream, options,
                                            /*clear_external_data=*/false),
            "Could not save sidecar");
  } else {
    ox::utils::FileWriteStream stream(path.string());
    require(ox::SerializeModelProtoToStream(model, stream, options),
            "Could not save model");
  }
#else
  require(threads == 1, "ONNX only supports sequential I/O in this benchmark");
  if (external)
    retained_payload = write_external(model, weights_path(path));
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  require(model.SerializeToOstream(&out), "Could not save model");
  out.close();
#endif
  sync_file(path);
  if (external)
    sync_file(weights_path(path));
  return retained_payload;
}

void infer_shapes(ModelProto &model) {
#ifdef BENCH_ONNX_LIGHT
  ox::core::shapes::InferShapesModel(model);
#else
  ox::shape_inference::InferShapes(model, ox::OpSchemaRegistry::Instance(),
                                   ox::ShapeInferenceOptions(true, 1, true));
#endif
}

void validate_shapes(const ModelProto &model, int width) {
  for (const auto &value : model.graph().output()) {
    const auto &shape = value.type().tensor_type().shape();
    require(shape.dim_size() == 2 && shape.dim(0).dim_value() == 1 &&
                shape.dim(1).dim_value() == width,
            "Incorrect inferred shape");
  }
}

class Bench {
public:
  Bench(int repeats, int warmup) : repeats_(repeats), warmup_(warmup) {}

  template <typename Prepare, typename Operation, typename Check>
  void measure(const char *operation, int files, int threads, Prepare prepare,
               Operation run, Check check) const {
    std::vector<double> samples;
    for (int i = 0; i < warmup_ + repeats_; ++i) {
      auto input = prepare();
      const auto begin = std::chrono::steady_clock::now();
      auto result = run(input);
      const auto end = std::chrono::steady_clock::now();
      check(input, result);
      if (i >= warmup_)
        samples.push_back(std::chrono::duration<double>(end - begin).count());
    }
    std::cout << operation << '\t' << files << '\t' << threads;
    for (double sample : samples)
      std::cout << '\t' << sample;
    std::cout << '\n';
  }

private:
  int repeats_, warmup_;
};

std::vector<std::string> make_payload(int width) {
  std::vector<std::string> payload;
  for (int branch = 0; branch < kBranches; ++branch)
    payload.emplace_back(static_cast<size_t>(kWidth) * width * 4,
                         char(branch + 1));
  return payload;
}

void collect(const fs::path &dir, int width, const Bench &bench) {
  const auto inline_path = dir / "inline.onnx";
  const auto fresh = [&] { return load_model(inline_path, 1, false); };
  const auto graph_only = [&] {
    auto model = fresh();
    model.mutable_graph()->clear_value_info();
    for (auto &output : *model.mutable_graph()->mutable_output())
      output.mutable_type()->mutable_tensor_type()->clear_shape();
    return model;
  };
  const auto none = [] { return 0; };
  const auto validate = [&](const auto &, const auto &model) {
    validate_model(model, width);
  };

  bench.measure(
      "metadata-read", 0, 1, fresh,
      [](const auto &model) { return read_metadata(model); },
      [](const auto &, size_t result) {
        require(result > 0, "Empty metadata");
      });
  bench.measure(
      "metadata-write", 0, 1,
      [&] {
        auto model = fresh();
        model.clear_metadata_props();
        return model;
      },
      [](auto &model) {
        write_metadata(model);
        return 0;
      },
      [](const auto &model, size_t) {
        require(model.metadata_props_size() == 1, "Missing model metadata");
      });
  bench.measure(
      "shape-inference", 0, 1, graph_only,
      [](auto &model) {
        infer_shapes(model);
        return 0;
      },
      [&](const auto &model, int) { validate_shapes(model, width); });
  {
    const auto payload = make_payload(width);
    bench.measure(
        "build-model", 0, 1, none,
        [&](int) { return build_model(payload, width); }, validate);
  }
#ifdef BENCH_ONNX_LIGHT
  bench.measure(
      "graph-annotations", 0, 1, graph_only,
      [](auto &model) {
        ox::core::compute::ComputeContext context;
        context.Compute(model);
        context.WriteToModel(model);
        return 0;
      },
      [&](const auto &model, int) {
        validate_shapes(model, width);
        bool annotated = false;
        for (const auto &node : model.graph().node())
          for (const auto &entry : node.metadata_props())
            annotated |=
                std::string_view(entry.key()).starts_with("onnx_light.");
        require(annotated, "Missing graph annotations");
      });
  bench.measure(
      "optimize", 0, 1, fresh,
      [](const auto &model) {
        return ox::core::builder::OptimizeModel(model, {}, schema_lookup());
      },
      [&](const auto &, const auto &model) {
        validate_model(model, width, true);
      });
#endif
  bench.measure(
      "serialize", 0, 1, fresh,
      [](const auto &model) {
        std::string bytes;
        require(model.SerializeToString(&bytes), "Could not serialize model");
        return bytes;
      },
      [&](const auto &, const auto &bytes) {
        require(bytes.size() >
                    static_cast<size_t>(kBranches) * kWidth * width * 4,
                "Serialized payload is incomplete");
      });
  {
    std::ifstream in(inline_path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    std::string wire(fs::file_size(inline_path), '\0');
    in.read(wire.data(), wire.size());
    bench.measure(
        "deserialize", 0, 1, none,
        [&](int) {
          ModelProto model;
          require(model.ParseFromString(wire), "Could not parse model bytes");
          return model;
        },
        validate);
  }
  for (int files : {1, 2}) {
    const bool external = files == 2;
    const auto source = external ? dir / "external.onnx" : inline_path;
    for (int threads : {1, 4}) {
#ifndef BENCH_ONNX_LIGHT
      if (threads != 1)
        continue;
#endif
      bench.measure(
          "read-model", files, threads, none,
          [&](int) { return load_model(source, threads, external); }, validate);
      const auto target = dir / "output.onnx";
      bool checked = false;
      bench.measure(
          "write-model", files, threads, fresh,
          [&](auto &model) {
            return save_model(model, target, threads, external);
          },
          [&](const auto &, const auto &) {
            if (!checked) {
              validate_model(load_model(target, 1, external), width);
              checked = true;
            }
            fs::remove(target);
            if (external)
              fs::remove(weights_path(target));
          });
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(
        argc >= 4,
        "Usage: model_benchmark generate DIR MIB | run DIR MIB REPEATS WARMUP");
    const std::string_view command(argv[1]);
    const fs::path dir(argv[2]);
    const int width = 64 * integer(argv[3], 1, 2000);
#ifdef BENCH_ONNX_LIGHT
    ox::onnx_shapes::RegisterShapeFunctions();
    ox::onnx_patterns::RegisterPatterns();
#else
    if (command == "generate" && argc == 4) {
      auto model = build_model(make_payload(width), width);
      validate_model(model, width);
      save_model(model, dir / "inline.onnx", 1, false);
      save_model(model, dir / "external.onnx", 1, true);
      return 0;
    }
#endif
    require(command == "run" && argc == 6, "Invalid benchmark command");
    std::cout << std::setprecision(12);
    collect(dir, width,
            Bench(integer(argv[4], 1, 100), integer(argv[5], 0, 100)));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Model benchmark: " << error.what() << '\n';
    return 1;
  }
}
