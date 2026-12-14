// Native CPU TripoSR. Python is used only to create the ONNX bundle.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#if defined(__MINGW32__) && !defined(_stdcall)
// The ONNX Runtime headers use Microsoft's spelling even in strict C++17 mode.
#define _stdcall __stdcall
#endif
#define STBI_WINDOWS_UTF8
#else
#include <dlfcn.h>
#endif
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "marchingcubes.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

size_t elements(const std::vector<int64_t>& shape) {
    size_t count = 1;
    for (auto n : shape) {
        if (n <= 0 || static_cast<uint64_t>(n) > std::numeric_limits<size_t>::max() / count)
            throw std::runtime_error("Invalid tensor shape");
        count *= static_cast<size_t>(n);
    }
    return count;
}

void save_floats(const fs::path& path, const std::vector<float>& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!out) throw std::runtime_error("Cannot write " + path.string());
}

Tensor load_tensor(const fs::path& path, std::vector<int64_t> shape) {
    Tensor t{std::move(shape), {}};
    auto count = elements(t.shape);
    if (fs::file_size(path) != count * sizeof(float))
        throw std::runtime_error("Incorrect tensor file size: " + path.string());
    t.data.resize(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(t.data.data()), static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    if (!in) throw std::runtime_error("Cannot read " + path.string());
    for (float value : t.data) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite input tensor");
    return t;
}

struct Bundle {
    std::map<std::string, std::string> values;
    explicit Bundle(const fs::path& root) {
        std::ifstream in(root / "manifest.txt");
        if (!in) throw std::runtime_error("No complete ONNX bundle at " + root.string() + "; run export_onnx.py first.");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto equal = line.find('=');
            if (equal != std::string::npos) values.emplace(line.substr(0, equal), line.substr(equal + 1));
        }
        if (integer("format_version") != 1 || values.at("precision") != "float32")
            throw std::runtime_error("Unsupported ONNX bundle format");
        for (const auto* key : {"image_size", "channels", "tokens", "blocks", "context_tokens", "context_channels", "plane_channels", "plane_size"}) {
            int value = integer(key);
            if (value <= 0 || value > 16384) throw std::runtime_error("Invalid bundle dimension");
        }
        if (integer("image_size") > 1024 || integer("plane_size") > 256 || integer("plane_channels") > 256 ||
            integer("channels") > 2048 || integer("tokens") > 4096 || integer("blocks") > 64 ||
            integer("context_channels") > 2048 || integer("context_tokens") > 4096 ||
            integer("image_blocks") < 0 || integer("image_blocks") > 64)
            throw std::runtime_error("Unsupported model dimensions");
        if (!(number("radius") > 0 && number("radius") <= 100) || !std::isfinite(number("density_bias")) ||
            !std::isfinite(number("density_threshold"))) throw std::runtime_error("Invalid renderer settings");
    }
    int integer(const std::string& key) const { return std::stoi(values.at(key)); }
    float number(const std::string& key) const { return std::stof(values.at(key)); }
};

void load_runtime(const fs::path& executable) {
    using GetApiBase = const OrtApiBase* (ORT_API_CALL*)();
#ifdef _WIN32
    auto library = LoadLibraryW((executable.parent_path() / L"onnxruntime.dll").c_str());
    if (!library) throw std::runtime_error("Cannot load onnxruntime.dll beside the executable; run build-native.ps1.");
    auto symbol = GetProcAddress(library, "OrtGetApiBase");
    GetApiBase entry;
    static_assert(sizeof(entry) == sizeof(symbol));
    std::memcpy(&entry, &symbol, sizeof(entry));
#else
    auto library = dlopen((executable.parent_path() / "libonnxruntime.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error("Cannot load libonnxruntime.so beside executable");
    auto entry = reinterpret_cast<GetApiBase>(dlsym(library, "OrtGetApiBase"));
#endif
    if (!entry) throw std::runtime_error("Runtime lacks OrtGetApiBase");
    const auto* api = entry()->GetApi(ORT_API_VERSION);
    if (!api) throw std::runtime_error("ONNX Runtime version does not match headers");
    Ort::InitApi(api);
    std::cout << "ONNX Runtime " << entry()->GetVersionString() << ", CPU, float32\n";
}

struct Stage {
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    Stage(Ort::Env& env, const fs::path& path, int threads) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
        options.DisableCpuMemArena();
        options.DisableMemPattern();
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        if (!fs::exists(path)) throw std::runtime_error("Missing model stage " + path.string());
        session = Ort::Session(env, path.c_str(), options);
    }
    void run(std::initializer_list<const char*> names, std::initializer_list<const Tensor*> tensors, Tensor& result) {
        if (names.size() != tensors.size() || names.size() != session.GetInputCount())
            throw std::runtime_error("ONNX stage input count mismatch");
        if (tensors.size() > 2) throw std::runtime_error("Too many stage inputs");
        std::array<Ort::Value, 2> inputs{Ort::Value{nullptr}, Ort::Value{nullptr}};
        size_t count = 0;
        for (const auto* t : tensors) {
            if (elements(t->shape) != t->data.size()) throw std::runtime_error("Tensor storage size mismatch");
            inputs[count++] = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(t->data.data()),
                t->data.size(), t->shape.data(), t->shape.size());
        }
        const char* output_names[] = {"output"};
        // Let ORT validate the expected shape and write directly into caller-owned storage.
        result.data.resize(elements(result.shape));
        auto output = Ort::Value::CreateTensor<float>(memory, result.data.data(), result.data.size(),
                                                     result.shape.data(), result.shape.size());
        session.Run(Ort::RunOptions{nullptr}, names.begin(), inputs.data(), count, output_names, &output, 1);
        for (auto value : result.data) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite ONNX output");
    }
};

struct Filter {
    int first;
    std::vector<float> weights;
};

// PyTorch's float32 antialiased bilinear filter, with half-pixel centers.
std::vector<Filter> resize_filters(int old_size, int output_size) {
    std::vector<Filter> output(output_size);
    const float scale = static_cast<float>(old_size) / output_size;
    const float support = std::max(1.f, scale);
    for (int index = 0; index < output_size; ++index) {
        const float center = (index + 0.5f) * scale;
        int first = std::max(0, static_cast<int>(center - support + .5f));
        int last = std::min(old_size, static_cast<int>(center + support + .5f));
        output[index].first = first;
        auto& weights = output[index].weights;
        float sum = 0;
        for (int j = first; j < last; ++j) {
            float weight = std::max(0.f, 1 - std::abs((j - center + .5f) * (1.f / support)));
            weights.push_back(weight);
            sum += weight;
        }
        if (sum == 0) throw std::runtime_error("Invalid resampling weights");
        for (auto& weight : weights) weight /= sum;
    }
    return output;
}

Tensor prepare_image(const fs::path& path, int size, bool keep_background) {
    int width = 0, height = 0, components = 0;
    if (!stbi_info(path.u8string().c_str(), &width, &height, &components) ||
        width <= 0 || height <= 0 || width > 32768 || height > 32768 || static_cast<int64_t>(width) * height > 32000000)
        throw std::runtime_error("Invalid/unsupported image or image exceeds 32 megapixels");
    stbi_uc* raw = stbi_load(path.u8string().c_str(), &width, &height, &components, 4);
    if (!raw) throw std::runtime_error(std::string("Cannot load image: ") + stbi_failure_reason());
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(raw, stbi_image_free);
    bool transparent = false;
    int left = width, top = height, right = 0, bottom = 0;
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        auto alpha = raw[(static_cast<size_t>(y) * width + x) * 4 + 3];
        transparent |= alpha < 255;
        if (alpha) { left = std::min(left, x); top = std::min(top, y); right = std::max(right, x + 1); bottom = std::max(bottom, y + 1); }
    }
    if (right <= left || bottom <= top) throw std::runtime_error("Input image is fully transparent");
    if (!transparent && !keep_background)
        throw std::runtime_error("Use a transparent PNG, or --keep-background for a prepared gray-background image.");
    int output_width = width, output_height = height, offset_x = 0, offset_y = 0;
    if (transparent) {
        output_width = output_height = static_cast<int>(std::nearbyint(std::max(right - left, bottom - top) / 0.85));
        offset_x = (output_width - (right - left)) / 2;
        offset_y = (output_height - (bottom - top)) / 2;
    } else { left = top = 0; right = width; bottom = height; }
    if (static_cast<int64_t>(output_width) * output_height > 48000000) throw std::runtime_error("Prepared image is too large");
    // Stream one padded source scanline instead of materializing a full float RGB canvas.
    auto horizontal = resize_filters(output_width, size), vertical = resize_filters(output_height, size);
    std::vector<float> row(output_width * 3, 127.f / 255), reduced(size * 3);
    Tensor result{{1, 3, size, size}, std::vector<float>(static_cast<size_t>(3) * size * size)};
    int cached_y = -1;
    for (int out_y = 0; out_y < size; ++out_y) {
        const auto& fy = vertical[out_y];
        for (size_t j = 0; j < fy.weights.size(); ++j) {
            if (fy.weights[j] == 0) continue;
            int y = fy.first + static_cast<int>(j);
            if (y != cached_y) {
                cached_y = y;
                int src_y = y - offset_y + top;
                if (src_y < top || src_y >= bottom) std::fill(row.begin(), row.end(), 127.f / 255);
                else for (int x = left; x < right; ++x) {
                    const auto* source = raw + (static_cast<size_t>(src_y) * width + x) * 4;
                    float alpha = source[3] / 255.f;
                    for (int c = 0; c < 3; ++c) {
                        float rgb = source[c] / 255.f * alpha + .5f * (1 - alpha);
                        row[(x - left + offset_x) * 3 + c] = static_cast<int>(rgb * 255.f) / 255.f;
                    }
                }
                for (int x = 0; x < size; ++x) for (int c = 0; c < 3; ++c) {
                    const auto& fx = horizontal[x];
                    float value = 0;
                    for (size_t k = 0; k < fx.weights.size(); ++k)
                        value += row[(fx.first + k) * 3 + c] * fx.weights[k];
                    reduced[c * size + x] = value;
                }
            }
            for (int c = 0; c < 3; ++c) for (int x = 0; x < size; ++x)
                result.data[(c * size + out_y) * size + x] += reduced[c * size + x] * fy.weights[j];
        }
    }
    return result;
}

Tensor infer_planes(Ort::Env& env, const fs::path& root, const Bundle& cfg, const Tensor& pixels, int threads, const fs::path& dump) {
    auto save = [&](const std::string& name, const Tensor& t) { if (!dump.empty()) save_floats(dump / name, t.data); };
    save("pixels.f32", pixels);
    std::cout << "Encoding image..." << std::endl;
    Tensor context{{1, cfg.integer("context_tokens"), cfg.integer("context_channels")}, {}};
    Stage(env, root / "image_encoder.onnx", threads).run({"pixels"}, {&pixels}, context);
    for (int i = 0; i < cfg.integer("image_blocks"); ++i) {
        std::ostringstream name;
        name << "image_block_" << std::setw(2) << std::setfill('0') << i << ".onnx";
        Tensor next{context.shape, {}};
        Stage(env, root / name.str(), threads).run({"hidden"}, {&context}, next);
        context = std::move(next);
    }
    save("context.f32", context);
    auto tokens = load_tensor(root / "tokens.f32", {1, cfg.integer("channels"), cfg.integer("tokens")});
    Tensor hidden{{1, cfg.integer("tokens"), cfg.integer("channels")}, {}};
    Stage(env, root / "backbone_in.onnx", threads).run({"tokens"}, {&tokens}, hidden);
    save("hidden_in.f32", hidden);
    for (int i = 0; i < cfg.integer("blocks"); ++i) {
        std::ostringstream name;
        name << "block_" << std::setw(2) << std::setfill('0') << i << ".onnx";
        std::cout << "Transformer block " << i + 1 << '/' << cfg.integer("blocks") << std::endl;
        Tensor next{hidden.shape, {}};
        Stage(env, root / name.str(), threads).run({"hidden", "context"}, {&hidden, &context}, next);
        hidden = std::move(next);
        std::ostringstream dump_name;
        dump_name << "hidden_" << std::setw(2) << std::setfill('0') << i << ".f32";
        save(dump_name.str(), hidden);
    }
    context = {};
    Tensor projected{tokens.shape, {}};
    Stage(env, root / "backbone_out.onnx", threads).run({"hidden", "residual"}, {&hidden, &tokens}, projected);
    tokens = {};
    hidden = {};
    Tensor planes{{3, cfg.integer("plane_channels"), cfg.integer("plane_size"), cfg.integer("plane_size")}, {}};
    Stage(env, root / "triplanes.onnx", threads).run({"tokens"}, {&projected}, planes);
    save("planes.f32", planes);
    return planes;
}

// Equivalent to grid_sample(..., align_corners=false, padding_mode=zeros).
void sample_features(const Tensor& planes, const float* positions, size_t count, float radius, Tensor& result) {
    const int channels = static_cast<int>(planes.shape.at(1)), size = static_cast<int>(planes.shape.at(2));
    result.shape = {static_cast<int64_t>(count), 3 * channels};
    result.data.resize(count * 3 * channels);
    auto coordinate = [=](float pos) {
        float normalized = (pos + radius) / (2 * radius) * 2 - 1;
        return ((normalized + 1) * size - 1) * .5f;
    };
    constexpr int axes[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (size_t i = 0; i < count; ++i) for (int plane = 0; plane < 3; ++plane) {
        float x = coordinate(positions[i * 3 + axes[plane][0]]);
        float y = coordinate(positions[i * 3 + axes[plane][1]]);
        int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
        float fx = x - ix, fy = y - iy;
        float* dest = result.data.data() + (i * 3 + plane) * channels;
        std::fill_n(dest, channels, 0.f);
        for (int dy = 0; dy <= 1; ++dy) for (int dx = 0; dx <= 1; ++dx) {
            int px = ix + dx, py = iy + dy;
            if (px < 0 || px >= size || py < 0 || py >= size) continue;
            const float weight = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy);
            const float* src = planes.data.data() + ((plane * channels) * size + py) * size + px;
            for (int c = 0; c < channels; ++c) dest[c] += src[c * size * size] * weight;
        }
    }
}

struct Mesh {
    std::vector<float> positions, colors, normals;
    std::vector<uint32_t> indices;
};

Mesh make_surface(const std::vector<float>& density, int size, float radius, float threshold) {
    auto bounds = std::minmax_element(density.begin(), density.end());
    if (!(*bounds.first < threshold && threshold < *bounds.second)) throw std::runtime_error("No surface found at density threshold");
    std::vector<double> vertices;
    std::vector<size_t> indices;
    std::array<double, 3> lower{0, 0, 0}, upper{double(size - 1), double(size - 1), double(size - 1)};
    mc::marching_cubes(lower, upper, size, size, size,
        [&](double x, double y, double z) { return density[(static_cast<size_t>(std::llround(x)) * size + std::llround(y)) * size + std::llround(z)]; },
        threshold, vertices, indices);
    Mesh mesh;
    mesh.indices.reserve(indices.size());
    mesh.positions.resize(vertices.size());
    mesh.normals.resize(vertices.size(), 0);
    for (size_t i = 0; i < vertices.size(); ++i) mesh.positions[i] = static_cast<float>(vertices[i] * (2 * radius / (size - 1)) - radius);
    for (size_t i = 0; i < indices.size(); i += 3) {
        size_t a = indices[i], b = indices[i + 1], c = indices[i + 2];
        // PyMCubes' table points toward the <= threshold side (outside).
        // Flipping individual faces by local gradients breaks adjacency at saddles.
        std::array<float, 3> u{}, v{}, n{};
        for (int j = 0; j < 3; ++j) {
            u[j] = mesh.positions[b * 3 + j] - mesh.positions[a * 3 + j];
            v[j] = mesh.positions[c * 3 + j] - mesh.positions[a * 3 + j];
        }
        n = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (length < 1e-15f) continue;
        for (auto index : {a, b, c}) {
            if (index > UINT32_MAX) throw std::runtime_error("Mesh exceeds GLB index limit");
            mesh.indices.push_back(static_cast<uint32_t>(index));
            for (int j = 0; j < 3; ++j) mesh.normals[index * 3 + j] += n[j];
        }
    }
    for (size_t i = 0; i < mesh.normals.size(); i += 3) {
        float norm = std::sqrt(mesh.normals[i] * mesh.normals[i] + mesh.normals[i + 1] * mesh.normals[i + 1] + mesh.normals[i + 2] * mesh.normals[i + 2]);
        if (norm > 0) for (int j = 0; j < 3; ++j) mesh.normals[i + j] /= norm;
        else mesh.normals[i + 2] = 1.f;
    }
    if (mesh.indices.empty()) throw std::runtime_error("Surface has no nondegenerate faces");
    return mesh;
}

void write_u32(std::ofstream& out, uint32_t value) {
    char bytes[4];
    for (int i = 0; i < 4; ++i) bytes[i] = static_cast<char>((value >> (8 * i)) & 255);
    out.write(bytes, 4);
}

void write_glb(const fs::path& path, const Mesh& mesh) {
    static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4, "GLB requires 32-bit floats/integers");
    const size_t count = mesh.positions.size() / 3;
    if (mesh.normals.size() != mesh.positions.size() || mesh.colors.size() != mesh.positions.size()) throw std::runtime_error("Mesh attribute size mismatch");
    std::array<float, 3> minimum{INFINITY, INFINITY, INFINITY}, maximum{-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i < count; ++i) for (int c = 0; c < 3; ++c) {
        minimum[c] = std::min(minimum[c], mesh.positions[i * 3 + c]);
        maximum[c] = std::max(maximum[c], mesh.positions[i * 3 + c]);
    }
    size_t attribute_bytes = mesh.positions.size() * sizeof(float), index_bytes = mesh.indices.size() * sizeof(uint32_t);
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << std::setprecision(9) << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"lowmem C++ ONNX Runtime\"},"
         // TripoSR uses Z-up; glTF uses Y-up. Preserve model coordinates in the accessors.
         << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0,\"rotation\":[-0.707106781,0,0,0.707106781]}],"
         << "\"buffers\":[{\"byteLength\":" << attribute_bytes * 3 + index_bytes << "}],\"bufferViews\":[";
    for (int i = 0; i < 4; ++i) {
        if (i) json << ',';
        json << "{\"buffer\":0,\"byteOffset\":" << i * attribute_bytes << ",\"byteLength\":" << (i == 3 ? index_bytes : attribute_bytes)
             << ",\"target\":" << (i == 3 ? 34963 : 34962) << '}';
    }
    json << "],\"accessors\":[";
    for (int i = 0; i < 4; ++i) {
        if (i) json << ',';
        json << "{\"bufferView\":" << i << ",\"componentType\":" << (i == 3 ? 5125 : 5126)
             << ",\"count\":" << (i == 3 ? mesh.indices.size() : count) << ",\"type\":\"" << (i == 3 ? "SCALAR" : "VEC3") << '"';
        if (i == 0) json << ",\"min\":[" << minimum[0] << ',' << minimum[1] << ',' << minimum[2] << "],\"max\":[" << maximum[0] << ',' << maximum[1] << ',' << maximum[2] << ']';
        json << '}';
    }
    json << "],\"materials\":[{\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"roughnessFactor\":0.8}}],"
         << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2},\"indices\":3,\"material\":0}]}]}";
    std::string text = json.str();
    while (text.size() % 4) text += ' ';
    size_t binary_size = attribute_bytes * 3 + index_bytes;
    if (28 + text.size() + binary_size > UINT32_MAX) throw std::runtime_error("GLB exceeds 4 GB");
    std::ofstream out(path, std::ios::binary);
    write_u32(out, 0x46546C67); write_u32(out, 2); write_u32(out, static_cast<uint32_t>(28 + text.size() + binary_size));
    write_u32(out, static_cast<uint32_t>(text.size())); write_u32(out, 0x4E4F534A); out.write(text.data(), static_cast<std::streamsize>(text.size()));
    write_u32(out, static_cast<uint32_t>(binary_size)); write_u32(out, 0x004E4942);
    for (const auto* values : {&mesh.positions, &mesh.normals, &mesh.colors})
        out.write(reinterpret_cast<const char*>(values->data()), static_cast<std::streamsize>(attribute_bytes));
    out.write(reinterpret_cast<const char*>(mesh.indices.data()), static_cast<std::streamsize>(index_bytes));
    out.close();
    if (!out) throw std::runtime_error("Cannot write GLB " + path.string());
}

Mesh extract_mesh(Ort::Env& env, const fs::path& root, const Bundle& cfg, const Tensor& planes, int resolution, int chunk, int threads, const fs::path& dump) {
    const float radius = cfg.number("radius"), bias = cfg.number("density_bias");
    const size_t total = static_cast<size_t>(resolution) * resolution * resolution;
    std::vector<float> density(total);
    Stage decoder(env, root / "decoder.onnx", threads);
    Tensor features, raw;
    std::vector<float> positions;
    auto decode = [&](const float* points, size_t count) {
        sample_features(planes, points, count, radius, features);
        raw.shape = {static_cast<int64_t>(count), 4};
        decoder.run({"features"}, {&features}, raw);
    };
    int next_progress = 10;
    for (size_t first = 0; first < total; first += chunk) {
        size_t count = std::min(static_cast<size_t>(chunk), total - first);
        positions.resize(count * 3);
        for (size_t i = 0; i < count; ++i) {
            size_t id = first + i;
            positions[i * 3] = (id / (resolution * resolution)) * (2 * radius / (resolution - 1)) - radius;
            positions[i * 3 + 1] = ((id / resolution) % resolution) * (2 * radius / (resolution - 1)) - radius;
            positions[i * 3 + 2] = (id % resolution) * (2 * radius / (resolution - 1)) - radius;
        }
        decode(positions.data(), count);
        for (size_t i = 0; i < count; ++i) {
            density[first + i] = std::exp(raw.data[i * 4] + bias);
            if (!std::isfinite(density[first + i])) throw std::runtime_error("Nonfinite model density");
        }
        int progress = static_cast<int>((first + count) * 100 / total);
        if (progress >= next_progress) { std::cout << "Density sampling " << progress << "%\n"; next_progress += 10; }
    }
    if (!dump.empty()) save_floats(dump / "density.f32", density);
    auto mesh = make_surface(density, resolution, radius, cfg.number("density_threshold"));
    std::vector<float>().swap(density);
    mesh.colors.resize(mesh.positions.size());
    for (size_t first = 0; first < mesh.positions.size() / 3; first += chunk) {
        size_t count = std::min(static_cast<size_t>(chunk), mesh.positions.size() / 3 - first);
        decode(mesh.positions.data() + first * 3, count);
        for (size_t i = 0; i < count; ++i) for (int c = 0; c < 3; ++c)
            mesh.colors[(first + i) * 3 + c] = 1 / (1 + std::exp(-raw.data[i * 4 + c + 1]));
    }
    return mesh;
}

void self_test(const fs::path& output) {
    constexpr int size = 32;
    std::vector<float> field(size * size * size);
    for (int x = 0; x < size; ++x) for (int y = 0; y < size; ++y) for (int z = 0; z < size; ++z) {
        float a = 2.f * x / (size - 1) - 1 - .17f, b = 2.f * y / (size - 1) - 1 + .09f, c = 2.f * z / (size - 1) - 1 - .05f;
        field[(x * size + y) * size + z] = .4f - std::sqrt(a * a + b * b + c * c);
    }
    auto mesh = make_surface(field, size, 1, 0);
    mesh.colors.resize(mesh.positions.size(), .7f);
    double volume = 0;
    std::map<std::pair<uint32_t, uint32_t>, int> edge_count;
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
        auto a = mesh.indices[i], b = mesh.indices[i + 1], c = mesh.indices[i + 2];
        const auto* p = &mesh.positions[a * 3]; const auto* q = &mesh.positions[b * 3]; const auto* r = &mesh.positions[c * 3];
        volume += (p[0] * (q[1] * r[2] - q[2] * r[1]) + p[1] * (q[2] * r[0] - q[0] * r[2]) + p[2] * (q[0] * r[1] - q[1] * r[0])) / 6.;
        for (auto edge : {std::make_pair(a, b), std::make_pair(b, c), std::make_pair(c, a)}) {
            if (edge.first > edge.second) std::swap(edge.first, edge.second);
            ++edge_count[edge];
        }
    }
    if (volume < .24 || volume > .29) throw std::runtime_error("Sphere volume or winding test failed");
    for (auto edge : edge_count) if (edge.second != 2) throw std::runtime_error("Sphere is not watertight");
    write_glb(output, mesh);
    std::cout << "PASS: native marching cubes, outward winding, watertight sphere and GLB writer\n";
}

int main(int argc, char** argv) {
    try {
        fs::path root = "models/onnx-fp32", image, output = "output/native/mesh.glb", input_tensor, dump;
        int resolution = 64, chunk = 2048, threads = 2;
        bool keep = false, test = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto value = [&]() -> std::string { if (++i >= argc) throw std::runtime_error("Missing value for " + arg); return argv[i]; };
            if (arg == "--model-dir") root = fs::u8path(value());
            else if (arg == "--output") output = fs::u8path(value());
            else if (arg == "--tensor") input_tensor = fs::u8path(value());
            else if (arg == "--dump") dump = fs::u8path(value());
            else if (arg == "--resolution") resolution = std::stoi(value());
            else if (arg == "--chunk-size") chunk = std::stoi(value());
            else if (arg == "--threads") threads = std::stoi(value());
            else if (arg == "--keep-background") keep = true;
            else if (arg == "--self-test") test = true;
            else if (arg == "--help" || arg == "-h") {
                std::cout << "lowmem image.png [--model-dir models/onnx-fp32] [--output output/native/mesh.glb]\n"
                          << "  --resolution 64 --chunk-size 2048 --threads 2 --keep-background\n"
                          << "  --tensor pixels.f32  Use prepared float32 NCHW tensor instead of image\n"
                          << "  --dump folder        Write intermediate tensors for validation\n"
                          << "  --self-test          Test native mesh extraction without weights\n";
                return 0;
            } else if (arg.rfind("--", 0) == 0) throw std::runtime_error("Unknown option " + arg);
            else if (image.empty()) image = fs::u8path(arg);
            else throw std::runtime_error("Only one input image is supported per run");
        }
        if (resolution < 32 || resolution > 256 || chunk < 1 || chunk > 1048576 || threads < 1 || threads > 64)
            throw std::runtime_error("Resolution must be 32–256; chunk size 1–1048576; threads 1–64");
        if (output.extension() != ".glb" && output.extension() != ".GLB")
            throw std::runtime_error("Output must have a .glb extension");
        if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
        if (test) { self_test(output); return 0; }
        if (image.empty() && input_tensor.empty()) throw std::runtime_error("Provide an image. See --help.");
        if (!image.empty() && !input_tensor.empty()) throw std::runtime_error("Choose an image or --tensor");
        Bundle cfg(root);
        if (cfg.integer("fixture")) std::cout << "TEST FIXTURE: random weights, not a reconstructed TripoSR object.\n";
        if (!dump.empty()) fs::create_directories(dump);
        load_runtime(fs::absolute(fs::u8path(argv[0])));
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "lowmem");
        env.DisableTelemetryEvents();
        auto started = std::chrono::steady_clock::now();
        int size = cfg.integer("image_size");
        auto pixels = input_tensor.empty() ? prepare_image(image, size, keep) : load_tensor(input_tensor, {1, 3, size, size});
        auto planes = infer_planes(env, root, cfg, pixels, threads, dump);
        pixels = {};
        auto mesh = extract_mesh(env, root, cfg, planes, resolution, chunk, threads, dump);
        write_glb(output, mesh);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::ofstream report(output.parent_path() / (output.stem().string() + ".json"));
        report << "{\n  \"device\": \"cpu\",\n  \"runtime\": \"onnxruntime\",\n  \"fixture\": " << (cfg.integer("fixture") ? "true" : "false")
               << ",\n  \"vertices\": " << mesh.positions.size() / 3 << ",\n  \"faces\": " << mesh.indices.size() / 3
               << ",\n  \"resolution\": " << resolution << ",\n  \"threads\": " << threads << ",\n  \"chunk_size\": " << chunk
               << ",\n  \"elapsed_seconds\": " << seconds;
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS counters{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
            report << ",\n  \"peak_working_set_mb\": " << counters.PeakWorkingSetSize / (1024. * 1024.);
#endif
        report << "\n}\n";
        report.close();
        if (!report) throw std::runtime_error("Cannot write run report");
        std::cout << "Saved " << output << " (" << mesh.positions.size() / 3 << " vertices, " << mesh.indices.size() / 3 << " faces), " << seconds << " seconds\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "Error: " << e.what() << '\n'; return 1; }
}
